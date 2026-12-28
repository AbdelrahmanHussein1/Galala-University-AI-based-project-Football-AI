// The stadium crowd: every seat (and the person on it) is one instance of a single low-poly mesh, drawn in one call with
// Graphics.RenderMeshPrimitives. Per-instance data (position, facing, shirt colour, animation) comes from a StructuredBuffer indexed by
// SV_InstanceID, so there are no GameObjects, no per-instance transforms on the CPU and no 1023-instance batches.
//
// Vertex data of the fan mesh (CrowdRenderer.BuildFanMesh):
//   COLOR.rgb  fixed colour       COLOR.a  0 = fixed (seat, hair, shoes)  0.5 = skin (tinted per fan)  1 = shirt (instance colour)
//   TEXCOORD0.x  1 for the person (collapses to nothing on an empty seat)    TEXCOORD0.y  1 for the arms (raised when cheering)
//   TEXCOORD0.z  weight of the upper body in the bob (0 seat ... 1 head)
// Lit by the main light (with its shadows, so the roofs shade the rows) plus ambient; drawn by the forward-only pass, which the
// Deferred renderer of this project runs after its GBuffer pass.
Shader "Stadium/CrowdInstanced"
{
    Properties
    {
        _Brightness ("Brightness", Float) = 1
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" "Queue" = "Geometry" }

        Pass
        {
            Name "ForwardOnly"
            Tags { "LightMode" = "UniversalForwardOnly" }
            Cull Back
            ZWrite On

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #pragma multi_compile_fog

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct CrowdInstance
            {
                float3 position;   // the seat, on the tread
                float yaw;         // radians, the direction the fan looks in
                float4 color;      // shirt colour; a = 0 for an empty seat
                float4 anim;       // x phase, y speed, z scale, w random 0..1
            };
            StructuredBuffer<CrowdInstance> _Crowd;
            float _CrowdTime;      // unscaled seconds: the fans do not speed up with the match
            float _CrowdCheer;     // 0 (a quiet match) .. 1 (a goal has just been scored)
            float _Brightness;

            struct Attributes
            {
                float3 positionOS : POSITION;
                float3 normalOS : NORMAL;
                float4 color : COLOR;
                float3 uv : TEXCOORD0;
                uint instanceID : SV_InstanceID;
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 positionWS : TEXCOORD0;
                float3 normalWS : TEXCOORD1;
                float3 albedo : TEXCOORD2;
                float fogFactor : TEXCOORD3;
            };

            float3 SkinTone(float r)
            {
                float3 light = float3(0.89, 0.67, 0.55), mid = float3(0.70, 0.48, 0.34), dark = float3(0.36, 0.22, 0.15);
                return r < 0.5 ? lerp(light, mid, r * 2.0) : lerp(mid, dark, (r - 0.5) * 2.0);
            }

            Varyings vert(Attributes input)
            {
                CrowdInstance inst = _Crowd[input.instanceID];
                float3 p = input.positionOS * inst.anim.z;
                float3 n = input.normalOS;

                // Empty seat: the person collapses into the seat.
                p *= 1.0 - input.uv.x * (1.0 - step(0.01, inst.color.a));

                // A fan moves if the crowd is excited enough for this fan: always a little, much more after a goal.
                float excite = saturate(inst.anim.w * 1.6 - 1.0 + _CrowdCheer * 1.5);
                float t = _CrowdTime * inst.anim.y + inst.anim.x;
                float bob = sin(t) * (0.012 + 0.07 * excite) * input.uv.z;
                float sway = sin(t * 0.5 + 1.3) * (0.01 + 0.05 * excite) * input.uv.z;
                // Arms: up while cheering (rotate about the shoulder at y 0.93, z -0.05).
                float armAngle = excite * _CrowdCheer * (2.4 + 0.5 * sin(t * 1.7)) * input.uv.y;
                float c = cos(armAngle), s = sin(armAngle);
                float2 rel = p.yz - float2(0.93, -0.05);
                float2 rot = float2(c * rel.x + s * rel.y, -s * rel.x + c * rel.y);
                p.yz = lerp(p.yz, rot + float2(0.93, -0.05), input.uv.y);
                p.y += bob + (excite * _CrowdCheer * 0.12 * (0.5 + 0.5 * sin(t * 1.3)) * input.uv.z);
                p.x += sway;

                float cy = cos(inst.yaw), sy = sin(inst.yaw);
                float3 world = inst.position + float3(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
                float3 nWS = float3(cy * n.x + sy * n.z, n.y, -sy * n.x + cy * n.z);

                float a = input.color.a;
                float3 tint = a > 0.75 ? inst.color.rgb : (a > 0.25 ? SkinTone(frac(inst.anim.w * 7.31)) : float3(1, 1, 1));
                Varyings o;
                o.positionWS = world;
                o.positionCS = TransformWorldToHClip(world);
                o.normalWS = nWS;
                o.albedo = input.color.rgb * tint;
                o.fogFactor = ComputeFogFactor(o.positionCS.z);
                return o;
            }

            half4 frag(Varyings i) : SV_Target
            {
                float3 n = normalize(i.normalWS);
                float4 shadowCoord = TransformWorldToShadowCoord(i.positionWS);
                Light light = GetMainLight(shadowCoord);
                float ndl = saturate(dot(n, light.direction));
                float3 ambient = SampleSH(n);
                float3 lit = i.albedo * (light.color * (ndl * light.shadowAttenuation) + ambient) * _Brightness;
                lit = MixFog(lit, i.fogFactor);
                return half4(lit, 1);
            }
            ENDHLSL
        }
    }
    Fallback Off
}
