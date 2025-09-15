using System.Collections.Generic;
using System.IO;
using System.Text;
using Unity.XR.CoreUtils;
using UnityEngine;
using UnityEngine.InputSystem;
using TMPro;

[DefaultExecutionOrder(50)]
public class ControllerPathRecorder : MonoBehaviour
{
    [Header("Targets")]
    public Transform controller;              // the thing you want to track (e.g., Left Controller)
    public Transform origin;                  // XR Origin; positions will be saved relative to this

    [Header("Sampling")]
    public float sampleHz = 60f;              // downsample rate

    [Header("Overlay")]
    public TMP_Text recLabel;           // assign the small TMP in Canvas
    public Color idleColor = Color.white;
    public Color recColor = Color.red;

    [Header("Storage")]
    public string participantId = "P018";
    public string baseDir = @"C:\Users\akadmani\Desktop\UserStudy\data";
    public string taskFolder = "task2";

    // --- runtime ---
    float nextSampleAt;
    bool trialActive = false;
    float trialStartTime;
    int trialId = -1;
    string cueId = "";
    float lvlT, lvlL, lvlR, lvlB;       // cue levels for logging

    StreamWriter writer;
    string csvPath;
    string sessionId;
    public string recorderTag; 

    void Awake()
    {
        if (controller == null) controller = transform;
        if (origin == null)
            origin = FindAnyObjectByType<Unity.XR.CoreUtils.XROrigin>()?.transform ?? controller.root;

        sessionId = System.DateTime.UtcNow.ToString("yyyyMMdd_HHmmss");
        // file path
        var dir = Path.Combine(baseDir, participantId, taskFolder);
        Directory.CreateDirectory(dir);
        csvPath = Path.Combine(dir, $"task2_data_{sessionId}_{recorderTag}.csv");

        writer = new StreamWriter(csvPath, false, Encoding.UTF8, 1 << 16);
        writer.WriteLine("participant_id,session_id,trial_id,cue_id,T,L,R,B,active,t_rel_s,utc_iso,px,py,pz");

        if (recLabel) recLabel.color = idleColor;

        nextSampleAt = Time.time;
    }

    void OnDestroy()
    {
        try { writer?.Flush(); writer?.Dispose(); } catch { }
    }

    public void StartTrial(int id, string cue, float T, float L, float R, float B)
    {
        trialActive = true;
        trialStartTime = Time.time;
        trialId = id;
        cueId = cue;
        lvlT = T; lvlL = L; lvlR = R; lvlB = B;
        if (recLabel) recLabel.color = recColor;
    }

    public void StopTrial()
    {
        trialActive = false;
        if (recLabel) recLabel.color = idleColor;
    }

    void Update()
    {
        if (Time.time < nextSampleAt) return;
        nextSampleAt = Time.time + (1f / Mathf.Max(1f, sampleHz));

        // position relative to origin
        var worldP = controller.position;
        var localP = origin ? origin.InverseTransformPoint(worldP) : worldP;

        bool active = trialActive;
        string tRel = active ? (Time.time - trialStartTime).ToString("F6") : "";

        // write row
        var iso = System.DateTime.UtcNow.ToString("o");
        writer.WriteLine(
        $"{participantId},{sessionId},{(active ? trialId : -1)},{(active ? cueId : "")}," +
        $"{lvlT:F3},{lvlL:F3},{lvlR:F3},{lvlB:F3},{(active ? 1 : 0)},{tRel}," +
        $"{iso},{localP.x:F6},{localP.y:F6},{localP.z:F6}");
        writer.Flush(); // small files; keep simple
    }
}
