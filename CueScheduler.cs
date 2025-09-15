// Assets/Scripts/CueScheduler.cs
using UnityEngine;
using System.Net.Sockets;
using System.Net;
using System.Text;
using System;
using System.Collections.Generic;

[DefaultExecutionOrder(40)]
public class CueScheduler : MonoBehaviour
{
    public ControllerPathRecorder recorder;  // assign in Inspector

    [Header("UDP")]
    public string remoteAddress = "127.0.0.1";
    public int remotePort = 7000;

    [Header("Signals & Order")]
    public TextAsset signalsJson;     // drop-in: task1_signals.json (20 items)
    [Range(0, 19)] public int participantIndex = 0 + 5; // picks 4 Williams rows: r, r+5, r+10, r+15

    [Header("Timing")]
    public float cueSeconds = 5f;
    public float restSeconds = 2f;

    [Header("Keys")]
    public KeyCode nextKey = KeyCode.N;
    public KeyCode panicKey = KeyCode.P;
    public KeyCode practiceKey = KeyCode.G;

    // HUD
    public TMPro.TMP_Text statusLabel;      // assign in Canvas
    public RectTransform arrowUI;           // Image pointing right at 0°, set active=false

    UdpClient udp;
    IPEndPoint ep;
    List<Cue> signals;           // canonical 20
    List<int> trialIdx;          // concatenated indices from 4 rows
    int trialPtr = 0;
    int trialId = 1;

    enum State { Idle, Running, Resting }
    State state = State.Idle;
    float stateEnd = 0f;

    [Serializable] class Cue { public string id; public float T, L, R, B; }

    [Header("Resume (optional)")]
    public bool resumeEnabled = false;   // tick to enable resume
    [Range(1, 4)] public int resumeSet = 1;
    [Range(1, 20)] public int resumeTrial = 1;


    void UpdateHUD(string mode)
    {
        int setSize = 20;
        int s = Mathf.Clamp(trialPtr / setSize + 1, 1, 4);
        int t = Mathf.Clamp(trialPtr % setSize + 1, 1, setSize);
        if (statusLabel) statusLabel.text = $"Set {s}/4  •  Trial {t}/20  •  Mode: {mode}";
    }
    void ApplyResumeIfRequested()
    {
        if (!resumeEnabled) return;

        int setSize = 20;
        int ptr = (Mathf.Clamp(resumeSet, 1, 4) - 1) * setSize
                + (Mathf.Clamp(resumeTrial, 1, setSize) - 1);

        ptr = Mathf.Clamp(ptr, 0, trialIdx.Count - 1);
        trialPtr = ptr;
        trialId = ptr + 1;

        UpdateHUD("Resumed");
        if (statusLabel) statusLabel.text += $"  •  Jumped to Set {resumeSet} / Trial {resumeTrial}";
    }


    static Vector2 CueDir(Cue c)
    {
        // R:+x, L:-x, T:+y, B:-y  (levels are 0,0.5,1.0)
        Vector2 v = new Vector2(c.R - c.L, c.T - c.B);
        return v.sqrMagnitude > 1e-6f ? v.normalized : Vector2.right;
    }

    void ShowArrowForCue(Cue c, bool on)
    {
        if (!arrowUI) return;
        arrowUI.gameObject.SetActive(on);
        if (!on) return;
        var d = CueDir(c);
        float ang = Mathf.Atan2(d.y, d.x) * Mathf.Rad2Deg;
        arrowUI.localEulerAngles = new Vector3(0, 0, ang);
    }


    void Awake()
    {
        udp = new UdpClient();
        ep = new IPEndPoint(IPAddress.Parse(remoteAddress), remotePort);

        // parse cues
        signals = new List<Cue>(JsonHelper.FromJsonArray<Cue>(signalsJson.text));
        if (signals.Count != 20) Debug.LogError("Expect 20 cues in task1_signals.json");

        // build Williams rows (n=20) and take 4 distinct rows per participant
        var rows = WilliamsRows(20);
        int step = 5;
        trialIdx = new List<int>(80);
        for (int b = 0; b < 4; b++)
        {
            var row = new List<int>(rows[(participantIndex + b * step) % 20]);
            // avoid boundary duplicate across blocks
            if (b > 0 && trialIdx.Count > 0 && trialIdx[trialIdx.Count -1] == row[0])
                row = Rotate(row, 1);
            trialIdx.AddRange(row);
        }
        Debug.Log($"Trial sequence built: {trialIdx.Count} cues");
        UpdateHUD("Session");
        ApplyResumeIfRequested();
        if (arrowUI) arrowUI.gameObject.SetActive(false);
    }

    void Update()
    {
        // panic zero any time
        if (Input.GetKeyDown(panicKey)) SendJson("{\"cmd\":\"panic\"}");

        switch (state)
        {
            case State.Idle:
                if (Input.GetKeyDown(practiceKey)) StartCue(practice: true);
                else if (Input.GetKeyDown(nextKey)) StartCue(practice: false);
                break;
            case State.Running:
                if (Time.time >= stateEnd) { StopCue(); BeginRest(); }
                break;
            case State.Resting:
                if (Time.time >= stateEnd) { state = State.Idle; UpdateHUD("Session"); }
                break;
        }
    }

    void StartCue(bool practice)
    {
        if (trialPtr >= trialIdx.Count) { Debug.Log("No more trials"); return; }
        var cue = signals[trialIdx[trialPtr]];
        var json = $"{{\"cmd\":\"start\",\"trial\":{trialId},\"id\":\"{cue.id}\",\"T\":{cue.T},\"L\":{cue.L},\"R\":{cue.R},\"B\":{cue.B},\"freq\":2.0,\"duty\":0.5,\"phase_first_deg\":40}}";
        SendJson(json);
        if (recorder) recorder.StartTrial(trialId, cue.id, cue.T, cue.L, cue.R, cue.B);

        ShowArrowForCue(cue, practice);
        UpdateHUD(practice ? "Practice" : "Session");

        state = State.Running;
        stateEnd = Time.time + cueSeconds;

        // remember if this was practice so StopCue knows whether to advance
        _practiceThisRun = practice;
    }
    bool _practiceThisRun = false;

    void StopCue()
    {
        SendJson($"{{\"cmd\":\"stop\",\"trial\":{trialId}}}");
        if (recorder) recorder.StopTrial();
        ShowArrowForCue(default, false);

        if (!_practiceThisRun) { trialPtr++; trialId++; }
    }

    void BeginRest()
    {
        state = State.Resting;
        stateEnd = Time.time + restSeconds;
    }

    void OnDestroy() { udp?.Dispose(); }

    void SendJson(string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        udp.Send(bytes, bytes.Length, ep);
    }

    // --- Williams helpers ---
    static List<List<int>> WilliamsRows(int n)
    {
        var baseRow = new List<int>(n);
        for (int j = 0; j < n; j++) baseRow.Add(j % 2 == 0 ? j / 2 : (n - 1 - j / 2));
        var rev = new List<int>(baseRow); rev.Reverse();

        var rows = new List<List<int>>(n);
        for (int i = 0; i < n; i++)
        {
            var src = (i % 2 == 0) ? baseRow : rev;
            var row = new List<int>(n);
            for (int j = 0; j < n; j++) row.Add((src[j] + i) % n);
            rows.Add(row);
        }
        return rows;
    }
    static List<int> Rotate(List<int> lst, int k)
    {
        k = ((k % lst.Count) + lst.Count) % lst.Count;
        var res = new List<int>(lst.Count);
        res.AddRange(lst.GetRange(k, lst.Count - k));
        res.AddRange(lst.GetRange(0, k));
        return res;
    }
}

// tiny JSON array helper (Unity’s JsonUtility needs a wrapper)
public static class JsonHelper
{
    [Serializable] private class Wrapper<T> { public T[] items; }
    public static T[] FromJsonArray<T>(string json)
    {
        return JsonUtility.FromJson<Wrapper<T>>("{\"items\":" + json + "}").items;
    }
}
