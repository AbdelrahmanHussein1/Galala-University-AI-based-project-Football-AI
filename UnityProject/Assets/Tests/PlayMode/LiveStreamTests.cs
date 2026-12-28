using System;
using System.Collections;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading.Tasks;
using FootballArena.Dashboard;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace FootballArena.Tests
{
    /// <summary>The dashboard's live video: MJPEG over a loopback socket, started and stopped cleanly.</summary>
    public class LiveStreamTests
    {
        GameObject cameraObject;
        int port;

        static int FreePort()
        {
            var l = new TcpListener(IPAddress.Loopback, 0);
            l.Start();
            int p = ((IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            return p;
        }

        [SetUp]
        public void SetUp()
        {
            cameraObject = new GameObject("StreamTestCamera") { tag = "MainCamera" };
            cameraObject.AddComponent<Camera>();
            cameraObject.transform.position = new Vector3(0f, 2f, -5f);
            port = FreePort();
            LiveStream.Stop();   // also puts the allowed origin back to the default
        }

        [TearDown]
        public void TearDown()
        {
            LiveStream.Stop();
            if (cameraObject != null) UnityEngine.Object.DestroyImmediate(cameraObject);
        }

        /// <summary>Reads the HTTP header and the first frames of /stream; returns the header text and the JPEG payload sizes and markers.</summary>
        static string ReadFrames(int port, int frames, out int[] sizes, out bool[] markers)
        {
            using (var client = new TcpClient())
            {
                client.Connect(IPAddress.Loopback, port);
                client.ReceiveTimeout = 10000;
                var s = client.GetStream();
                var req = Encoding.ASCII.GetBytes("GET /stream HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
                s.Write(req, 0, req.Length);
                string header = ReadUntil(s, "\r\n\r\n");
                sizes = new int[frames];
                markers = new bool[frames];
                for (int i = 0; i < frames; i++)
                {
                    string part = ReadUntil(s, "\r\n\r\n");            // --frame, Content-Type, Content-Length
                    int at = part.IndexOf("Content-Length: ", StringComparison.Ordinal);
                    Assert.GreaterOrEqual(at, 0, "part header: " + part);
                    int len = int.Parse(part.Substring(at + 16).Split('\r')[0]);
                    var body = new byte[len];
                    for (int got = 0; got < len;) { int r = s.Read(body, got, len - got); if (r <= 0) throw new EndOfStreamException(); got += r; }
                    sizes[i] = len;
                    markers[i] = len > 4 && body[0] == 0xFF && body[1] == 0xD8 && body[len - 2] == 0xFF && body[len - 1] == 0xD9;
                    ReadUntil(s, "\r\n");                                // the CRLF after the payload
                }
                return header;
            }
        }

        static string ReadUntil(NetworkStream s, string end)
        {
            var sb = new StringBuilder();
            while (!sb.ToString().EndsWith(end, StringComparison.Ordinal))
            {
                int b = s.ReadByte();
                if (b < 0) throw new EndOfStreamException(sb.ToString());
                sb.Append((char)b);
                if (sb.Length > 8192) throw new InvalidDataException("header too long");
            }
            return sb.ToString();
        }

        [UnityTest]
        public IEnumerator StreamsJpegFramesOverHttp()
        {
            StringAssert.StartsWith("started", LiveStream.Start(port, 320, 180, 30, 70));
            int[] sizes = null; bool[] markers = null; string header = null;
            var task = Task.Run(() => header = ReadFrames(port, 3, out sizes, out markers));
            float until = Time.realtimeSinceStartup + 20f;
            while (!task.IsCompleted && Time.realtimeSinceStartup < until) yield return null;
            Assert.IsTrue(task.IsCompleted, "no frames within 20 s: " + LiveStream.Status());
            if (task.IsFaulted) throw task.Exception.GetBaseException();

            StringAssert.Contains("200 OK", header);
            StringAssert.Contains("multipart/x-mixed-replace; boundary=frame", header);
            StringAssert.Contains("Access-Control-Allow-Origin: http://127.0.0.1:8765", header);
            StringAssert.Contains("no-cache", header);
            for (int i = 0; i < 3; i++)
            {
                Assert.IsTrue(markers[i], "frame " + i + " is not a JPEG (FF D8 ... FF D9), " + sizes[i] + " bytes");
                Assert.Greater(sizes[i], 500);
            }
            string status = LiveStream.Status();
            StringAssert.Contains("\"running\":true", status);
            Assert.IsTrue(System.Text.RegularExpressions.Regex.IsMatch(status, "\"framesSent\":[3-9]|\"framesSent\":\\d{2,}"), status);
            StringAssert.Contains("\"width\":320", status);
        }

        [UnityTest]
        public IEnumerator StartIsIdempotentAndStopReleasesThePort()
        {
            StringAssert.StartsWith("started", LiveStream.Start(port, 160, 90, 30, 60));
            StringAssert.StartsWith("already running", LiveStream.Start(port, 160, 90, 30, 60));
            yield return null;
            LiveStream.Stop();
            LiveStream.Stop();   // twice is fine
            StringAssert.Contains("\"running\":false", LiveStream.Status());
            var again = new TcpListener(IPAddress.Loopback, port);
            again.Start();       // throws if the stream still holds the port
            again.Stop();
            Assert.Pass();
        }

        [Test]
        public void AnswersCorsOnlyForTheDashboardOrigin()
        {
            LiveStream.AllowDashboardPort(8767);
            StringAssert.StartsWith("started", LiveStream.Start(port, 160, 90, 30, 60));
            Assert.AreEqual("http://127.0.0.1:8767", RequestOrigin(port, null));                     // no Origin header: the loopback one
            Assert.AreEqual("http://localhost:8767", RequestOrigin(port, "http://localhost:8767"));
            Assert.AreEqual("http://127.0.0.1:8767", RequestOrigin(port, "http://evil.example"));    // never echoed
            LiveStream.Stop();
            LiveStream.Start(port, 160, 90, 30, 60);
            Assert.AreEqual("http://127.0.0.1:8765", RequestOrigin(port, null));                     // Stop reset it to the default
        }

        static string RequestOrigin(int port, string origin)
        {
            using (var client = new TcpClient())
            {
                client.Connect(IPAddress.Loopback, port);
                client.ReceiveTimeout = 10000;
                var s = client.GetStream();
                var req = Encoding.ASCII.GetBytes("GET /status HTTP/1.1\r\nHost: 127.0.0.1\r\n" + (origin != null ? "Origin: " + origin + "\r\n" : "") + "\r\n");
                s.Write(req, 0, req.Length);
                var sb = new StringBuilder();
                var buf = new byte[1024];
                int n;
                while ((n = s.Read(buf, 0, buf.Length)) > 0) sb.Append(Encoding.ASCII.GetString(buf, 0, n));   // Connection: close
                foreach (string line in sb.ToString().Split('\n'))
                    if (line.StartsWith("Access-Control-Allow-Origin: ", StringComparison.Ordinal)) return line.Substring(29).Trim();
                return "";
            }
        }

        [Test]
        public void RefusesBadArguments()
        {
            StringAssert.StartsWith("error", LiveStream.Start(80, 320, 180, 30, 70));
            StringAssert.StartsWith("error", LiveStream.Start(port, 320, 180, 0, 70));
            StringAssert.Contains("\"running\":false", LiveStream.Status());
        }

        [UnityTest]
        public IEnumerator FrameRateSettingsComeBackAfterStop()
        {
            int vsync = QualitySettings.vSyncCount, target = Application.targetFrameRate;
            bool bg = Application.runInBackground;
            LiveStream.Start(port, 160, 90, 30, 60);
            yield return null;
            Assert.AreEqual(0, QualitySettings.vSyncCount);
            Assert.AreEqual(-1, Application.targetFrameRate);
            Assert.IsTrue(Application.runInBackground);
            LiveStream.Stop();
            Assert.AreEqual(vsync, QualitySettings.vSyncCount);
            Assert.AreEqual(target, Application.targetFrameRate);
            Assert.AreEqual(bg, Application.runInBackground);
        }
    }
}
