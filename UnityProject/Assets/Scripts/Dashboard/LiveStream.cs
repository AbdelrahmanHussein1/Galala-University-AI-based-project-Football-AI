#if UNITY_EDITOR || DEBUG   // the Editor and development builds (DEVELOPMENT_BUILD itself is deprecated as a script define)
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace FootballArena.Dashboard
{
    /// <summary>
    /// Live video of the match for the local dashboard: the match camera is rendered into its own RenderTexture (so it does
    /// not depend on the Game view repainting), read back asynchronously, JPEG encoded on two worker threads and served as
    /// MJPEG (multipart/x-mixed-replace) on 127.0.0.1 only. Each client always gets the newest frame; stale frames are skipped.
    ///
    ///   GET /stream  the video      GET /status  JSON counters
    ///
    /// Domain reload is off in this project, so statics survive Play sessions: Stop() runs when the runner is destroyed, when
    /// Play mode exits and when the application quits, and Start() is idempotent.
    /// </summary>
    public static class LiveStream
    {
        static Session session;

        /// <summary>Starts (or keeps) the stream and returns a status line. Same settings again do nothing; other settings restart it.</summary>
        public static string Start(int port, int width, int height, int fps, int quality)
        {
            if (!Application.isPlaying) return "error: not in Play mode";
            if (port < 1024 || port > 65535 || width < 64 || width > 3840 || height < 64 || height > 2160 || fps < 1 || fps > 240 || quality < 1 || quality > 100)
                return "error: bad arguments";
            if (session != null && session.Matches(port, width, height, fps, quality) && session.Running) return "already running " + session.Describe();
            StopSession();
            try
            {
                session = new Session(port, width, height, fps, quality);
                session.Begin();
                return "started " + session.Describe();
            }
            catch (Exception e)
            {
                var failed = session;
                session = null;
                if (failed != null) failed.End();
                return "error: " + e.Message;
            }
        }

        /// <summary>Stops the stream, releases the port and restores the frame rate settings. Safe to call at any time.</summary>
        public static void Stop()
        {
            StopSession();
            dashboardPort = 8765;   // back to the default origin
        }

        static void StopSession()
        {
            var s = session;
            session = null;
            if (s != null) s.End();
        }

        /// <summary>The dashboard page may be served from another port than 8765 (python dashboard/server.py --port N): its origin is then the one answered in CORS headers.</summary>
        public static void AllowDashboardPort(int port) { dashboardPort = port; }

        static int dashboardPort = 8765;

        /// <summary>JSON: running, clients, framesSent, encodeFps, renderFps, dropped, ...</summary>
        public static string Status()
        {
            var s = session;
            return s != null ? s.StatusJson() : "{\"running\":false}";
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void ResetStatics()
        {
            Stop();   // a stream left over from a session that did not end cleanly
        }

        // ---------------------------------------------------------------------------------------------------------
        sealed class Session
        {
            const int MaxInFlight = 3, MaxClients = 4;
            static readonly GraphicsFormat Format = GraphicsFormat.R8G8B8A8_SRGB;

            readonly int port, width, height, fps, quality;
            readonly double interval;
            readonly int frameBytes;
            readonly object frameLock = new object(), workLock = new object(), statLock = new object(), clientLock = new object();
            readonly Stack<byte[]> freeBuffers = new Stack<byte[]>();
            readonly List<TcpClient> clients = new List<TcpClient>();
            readonly Action<AsyncGPUReadbackRequest> onReadback;

            TcpListener listener;
            Thread acceptThread;
            Thread[] workers;
            const int EncoderThreads = 2;   // one JPEG encode of a detailed picture (a crowd) takes 10-16 ms: two in parallel keep the delivered rate at the render rate
            volatile bool running;
            GameObject host;
            Runner runner;
            RenderTexture rt;
            Camera camera;
            int generation;

            // the previous settings, put back by End()
            bool savedRunInBackground;
            int savedVSync, savedTargetFps;
            bool settingsSaved;

            // frame hand-over: raw pixels (main thread -> worker), JPEG (worker -> clients)
            byte[] pending, latestJpeg;
            long seq, ticketCounter, publishedTicket;

            // main thread
            double nextRender;
            volatile float timeScaleNow = 1f, maxDeltaNow = 0.333f;   // copied here on the main thread: Unity's Time is not readable from the socket threads
            int inFlight;
            long renderedTotal, loopTotal, droppedTotal, errors;
            double windowStart; long windowRendered, windowLoop; double renderFps, loopFps;

            // counters shared with the threads
            long encodedTotal, sentTotal, windowEncoded, lastJpegBytes;
            double encodeMs, encodeFps, encodeWindowStart;
            int clientCount;

            public bool Running { get { return running; } }

            public Session(int port, int width, int height, int fps, int quality)
            {
                this.port = port; this.width = width; this.height = height; this.fps = fps; this.quality = quality;
                interval = 1.0 / fps;
                frameBytes = width * height * 4;
                onReadback = OnReadback;
            }

            public bool Matches(int p, int w, int h, int f, int q) { return p == port && w == width && h == height && f == fps && q == quality; }

            public string Describe() { return "http://127.0.0.1:" + port + "/stream " + width + "x" + height + " @" + fps + " q" + quality; }

            public void Begin()
            {
                savedRunInBackground = Application.runInBackground;
                savedVSync = QualitySettings.vSyncCount;
                savedTargetFps = Application.targetFrameRate;
                settingsSaved = true;
                Application.runInBackground = true;
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = -1;

                listener = new TcpListener(IPAddress.Loopback, port);   // loopback only
                listener.Start(8);   // throws if the port is taken

                for (int i = 0; i < EncoderThreads + 2; i++) freeBuffers.Push(new byte[frameBytes]);   // one per encoder, one pending, one being filled
                rt = new RenderTexture(width, height, 24, Format) { name = "LiveStream", antiAliasing = 1, useMipMap = false, autoGenerateMips = false };
                rt.Create();

                running = true;
                workers = new Thread[EncoderThreads];
                for (int i = 0; i < workers.Length; i++)
                {
                    workers[i] = new Thread(EncodeLoop) { IsBackground = true, Name = "LiveStream encode " + i };
                    workers[i].Start();
                }
                acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "LiveStream accept" };
                acceptThread.Start();

                host = new GameObject("LiveStream") { hideFlags = HideFlags.HideAndDontSave };
                UnityEngine.Object.DontDestroyOnLoad(host);
                runner = host.AddComponent<Runner>();
                runner.owner = this;
                generation++;
                double now = Time.realtimeSinceStartupAsDouble;
                nextRender = windowStart = now;
                lock (statLock) encodeWindowStart = System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;
                Application.quitting += OnQuit;
#if UNITY_EDITOR
                UnityEditor.EditorApplication.playModeStateChanged += OnPlayMode;
#endif
            }

            void OnQuit() { LiveStream.Stop(); }

#if UNITY_EDITOR
            void OnPlayMode(UnityEditor.PlayModeStateChange change)
            {
                if (change == UnityEditor.PlayModeStateChange.ExitingPlayMode || change == UnityEditor.PlayModeStateChange.ExitingEditMode) LiveStream.Stop();
            }
#endif

            public void End()
            {
                running = false;
                generation++;   // readbacks still in flight are ignored
                Application.quitting -= OnQuit;
#if UNITY_EDITOR
                UnityEditor.EditorApplication.playModeStateChanged -= OnPlayMode;
#endif
                try { if (listener != null) listener.Stop(); } catch { }
                lock (clientLock) { foreach (var c in clients) { try { c.Close(); } catch { } } clients.Clear(); }
                lock (workLock) Monitor.PulseAll(workLock);
                lock (frameLock) Monitor.PulseAll(frameLock);
                if (workers != null) foreach (var w in workers) if (w != null && w != Thread.CurrentThread) w.Join(2000);
                if (acceptThread != null && acceptThread != Thread.CurrentThread) acceptThread.Join(2000);
                listener = null;
                if (runner != null) { runner.owner = null; }
                if (host != null) { if (Application.isPlaying) UnityEngine.Object.Destroy(host); else UnityEngine.Object.DestroyImmediate(host); host = null; }
                if (rt != null) { rt.Release(); UnityEngine.Object.Destroy(rt); rt = null; }
                if (settingsSaved)
                {
                    Application.runInBackground = savedRunInBackground;
                    QualitySettings.vSyncCount = savedVSync;
                    Application.targetFrameRate = savedTargetFps;
                    settingsSaved = false;
                }
                latestJpeg = null;
            }

            // ---- main thread: render + read back ----------------------------------------------------------------
            public void Tick()
            {
                if (!running) return;
                double now = Time.realtimeSinceStartupAsDouble;
                loopTotal++; windowLoop++;
                timeScaleNow = Time.timeScale; maxDeltaNow = Time.maximumDeltaTime;
                if (now - windowStart >= 1.0)
                {
                    double dt = now - windowStart;
                    renderFps = windowRendered / dt; loopFps = windowLoop / dt;
                    windowRendered = windowLoop = 0; windowStart = now;
                }
                if (now < nextRender - interval * 0.3) return;
                nextRender += interval;
                if (nextRender < now) nextRender = now;
                if (inFlight >= MaxInFlight) { droppedTotal++; return; }

                if (camera == null || !camera.isActiveAndEnabled) camera = Camera.main;
                if (camera == null) return;
                var previous = camera.targetTexture;
                camera.targetTexture = rt;
                camera.Render();
                camera.targetTexture = previous;
                renderedTotal++; windowRendered++;

                inFlight++;
                AsyncGPUReadback.Request(rt, 0, Format, onReadback);
            }

            void OnReadback(AsyncGPUReadbackRequest request)
            {
                inFlight--;
                if (!running) return;
                if (request.hasError) { errors++; return; }
                byte[] buffer = null;
                lock (workLock) { if (freeBuffers.Count > 0) buffer = freeBuffers.Pop(); }
                if (buffer == null) { droppedTotal++; return; }
                var data = request.GetData<byte>();
                Unity.Collections.NativeArray<byte>.Copy(data, buffer, frameBytes);   // the rows arrive in the order EncodeArrayToJPG expects: the picture is upright
                lock (workLock)
                {
                    if (pending != null) { freeBuffers.Push(pending); droppedTotal++; }   // the encoder is behind: newest wins
                    pending = buffer;
                    Monitor.Pulse(workLock);
                }
            }

            // ---- worker: JPEG encode ----------------------------------------------------------------------------
            void EncodeLoop()
            {
                var sw = new System.Diagnostics.Stopwatch();
                while (running)
                {
                    byte[] buffer;
                    long ticket;
                    lock (workLock)
                    {
                        while (pending == null && running) Monitor.Wait(workLock);
                        if (!running) return;
                        buffer = pending; pending = null;
                        ticket = ++ticketCounter;   // frames are numbered as they are taken: a slower encode of an older frame never replaces a newer one
                    }
                    byte[] jpeg = null;
                    sw.Restart();
                    try { jpeg = ImageConversion.EncodeArrayToJPG(buffer, Format, (uint)width, (uint)height, 0, quality); }
                    catch (Exception e) { Debug.LogWarning("LiveStream encode: " + e.Message); }
                    sw.Stop();
                    lock (workLock) freeBuffers.Push(buffer);
                    if (jpeg == null || jpeg.Length == 0) continue;
                    double ms = sw.Elapsed.TotalMilliseconds;
                    lock (statLock)
                    {
                        encodedTotal++; windowEncoded++; lastJpegBytes = jpeg.Length;
                        encodeMs = encodeMs <= 0 ? ms : encodeMs * 0.9 + ms * 0.1;
                        double now = System.Diagnostics.Stopwatch.GetTimestamp() / (double)System.Diagnostics.Stopwatch.Frequency;   // Unity's Time is main-thread only
                        if (now - encodeWindowStart >= 1.0) { encodeFps = windowEncoded / (now - encodeWindowStart); windowEncoded = 0; encodeWindowStart = now; }
                    }
                    lock (frameLock) { if (ticket > publishedTicket) { publishedTicket = ticket; latestJpeg = jpeg; seq++; Monitor.PulseAll(frameLock); } }
                }
            }

            // ---- sockets ----------------------------------------------------------------------------------------
            void AcceptLoop()
            {
                while (running)
                {
                    TcpClient c;
                    try { c = listener.AcceptTcpClient(); }
                    catch { return; }
                    bool ok;
                    lock (clientLock) { ok = running && clients.Count < MaxClients; if (ok) clients.Add(c); }
                    if (!ok) { try { c.Close(); } catch { } continue; }
                    var t = new Thread(() => Serve(c)) { IsBackground = true, Name = "LiveStream client" };
                    t.Start();
                }
            }

            void Serve(TcpClient client)
            {
                bool counted = false;
                try
                {
                    client.NoDelay = true;
                    client.ReceiveTimeout = 3000;
                    client.SendTimeout = 5000;
                    var stream = client.GetStream();
                    string origin;
                    string path = ReadRequest(stream, out origin);
                    if (path == "/stream")
                    {
                        Interlocked.Increment(ref clientCount); counted = true;
                        WriteAscii(stream, "HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-cache, no-store\r\nPragma: no-cache\r\n" +
                            "Access-Control-Allow-Origin: " + origin + "\r\nVary: Origin\r\nCross-Origin-Resource-Policy: cross-origin\r\nConnection: close\r\n\r\n");
                        long last = -1;
                        while (running)
                        {
                            byte[] jpeg;
                            lock (frameLock)
                            {
                                while (seq == last && running) Monitor.Wait(frameLock, 500);
                                if (!running) break;
                                if (seq == last) continue;
                                jpeg = latestJpeg; last = seq;
                            }
                            if (jpeg == null) continue;
                            WriteAscii(stream, "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + jpeg.Length.ToString(CultureInfo.InvariantCulture) + "\r\n\r\n");
                            stream.Write(jpeg, 0, jpeg.Length);
                            WriteAscii(stream, "\r\n");
                            Interlocked.Increment(ref sentTotal);
                        }
                    }
                    else if (path == "/status")
                    {
                        string body = StatusJson();
                        WriteAscii(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: " + origin + "\r\nContent-Length: " +
                            Encoding.UTF8.GetByteCount(body).ToString(CultureInfo.InvariantCulture) + "\r\nConnection: close\r\n\r\n" + body);
                    }
                    else WriteAscii(stream, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
                catch { /* the browser closed the connection, or Stop closed it */ }
                finally
                {
                    if (counted) Interlocked.Decrement(ref clientCount);
                    lock (clientLock) clients.Remove(client);
                    try { client.Close(); } catch { }
                }
            }

            /// <summary>Reads the request line and headers; returns the path ("" if not a GET) and the CORS origin to answer with (the dashboard's, never a wildcard).</summary>
            static string ReadRequest(NetworkStream stream, out string origin)
            {
                string loopback = "http://127.0.0.1:" + dashboardPort, localhost = "http://localhost:" + dashboardPort;
                origin = loopback;
                var buf = new byte[4096];
                int n = 0;
                while (n < buf.Length)
                {
                    int r = stream.Read(buf, n, buf.Length - n);
                    if (r <= 0) break;
                    n += r;
                    if (n >= 4 && IndexOfHeaderEnd(buf, n) >= 0) break;
                }
                string head = Encoding.ASCII.GetString(buf, 0, n);
                int eol = head.IndexOf("\r\n", StringComparison.Ordinal);
                if (head.IndexOf("\r\nOrigin: " + localhost, StringComparison.OrdinalIgnoreCase) >= 0) origin = localhost;
                string[] parts = (eol > 0 ? head.Substring(0, eol) : head).Split(' ');
                if (parts.Length < 2 || parts[0] != "GET") return "";
                int q = parts[1].IndexOf('?');
                return q >= 0 ? parts[1].Substring(0, q) : parts[1];
            }

            static int IndexOfHeaderEnd(byte[] b, int n)
            {
                for (int i = 3; i < n; i++) if (b[i] == '\n' && b[i - 1] == '\r' && b[i - 2] == '\n' && b[i - 3] == '\r') return i;
                return -1;
            }

            static void WriteAscii(NetworkStream s, string text)
            {
                var bytes = Encoding.UTF8.GetBytes(text);
                s.Write(bytes, 0, bytes.Length);
            }

            // ---- status -----------------------------------------------------------------------------------------
            public string StatusJson()
            {
                double enc, encMs; long encoded, jpegBytes;
                lock (statLock) { enc = encodeFps; encMs = encodeMs; encoded = encodedTotal; jpegBytes = lastJpegBytes; }
                var c = CultureInfo.InvariantCulture;
                return "{\"running\":" + (running ? "true" : "false") + ",\"port\":" + port + ",\"width\":" + width + ",\"height\":" + height +
                    ",\"targetFps\":" + fps + ",\"quality\":" + quality + ",\"clients\":" + Volatile.Read(ref clientCount) +
                    ",\"framesRendered\":" + Interlocked.Read(ref renderedTotal) + ",\"framesEncoded\":" + encoded + ",\"framesSent\":" + Interlocked.Read(ref sentTotal) +
                    ",\"renderFps\":" + renderFps.ToString("0.0", c) + ",\"encodeFps\":" + enc.ToString("0.0", c) + ",\"loopFps\":" + loopFps.ToString("0.0", c) +
                    ",\"encodeMs\":" + encMs.ToString("0.00", c) + ",\"jpegBytes\":" + jpegBytes + ",\"dropped\":" + Interlocked.Read(ref droppedTotal) +
                    ",\"readbackErrors\":" + Interlocked.Read(ref errors) + ",\"timeScale\":" + timeScaleNow.ToString("0.##", c) +
                    ",\"maxDeltaTime\":" + maxDeltaNow.ToString("0.###", c) + "}";
            }
        }

        // ---------------------------------------------------------------------------------------------------------
        [DefaultExecutionOrder(32000)]   // after the broadcast camera has moved this frame
        sealed class Runner : MonoBehaviour
        {
            internal Session owner;
            void LateUpdate() { if (owner != null) owner.Tick(); }
            void OnDestroy() { if (owner != null && session == owner) LiveStream.Stop(); }   // a restart destroys the old runner late: it must not stop the new session
            void OnApplicationQuit() { if (owner != null && session == owner) LiveStream.Stop(); }
        }
    }
}
#endif
