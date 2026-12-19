// door_logic.h -- how the doorbell turns model outputs into decisions. THIS IS THE FILE TO IMPROVE.
//
// Two steps:
//   1. Detector: the models run on sliding windows many times a second. A Detector decides when a
//      run of outputs really is a word or a gesture: sure enough (thr), enough of the recent runs agree
//      (need of the last win runs), and not too soon after the last one (cool).
//      TEAM 12 CHANGE (our deliberate improvement): the kit asked for `need` runs IN A ROW. Our knocks
//      flicker (knock 0.97, circle, knock 0.98, knock 0.97...) so a single odd window reset the count and
//      the visitor was lost. Now a class fires when it wins `need` of the last `win` runs (a vote).
//      With win <= need this is exactly the kit's rule, so the 'before' runs are the kit's behaviour.
//   2. Door: the rules of the door. A wave or knock wakes it ("visitor"); within `awake` seconds
//      one command is taken; tilt is the owner's do-not-disturb; everything else is ignored.
//
// All the numbers live in Settings and can be changed without re-uploading:  SET word_thr=0.9
// doorbell_twin.py runs exactly this logic on your laptop, so you can try settings in seconds.
#pragma once
#include <string.h>

struct Settings {
  // TEAM 12 FINAL SETTINGS, chosen on day 1 with the twin and frozen (kit defaults in brackets)
  int   word_hop = 5;       // run the word model every N feature frames (1 frame = 20 ms)   [10]
  float word_thr = 0.80f;   // how sure (softmax probability)
  int   word_need = 2;      // this many runs in a row must agree
  float word_cool = 1.0f;   // seconds to ignore words after one is found
  int   gest_hop = 10;      // run the gesture model every N motion samples (1 sample = 20 ms)
  float gest_thr = 0.70f;    // [0.80]
  int   gest_need = 3;        // [2] a gesture must win 3 runs in a row: kills most false wake-ups
  float gest_cool = 2.0f;
  int   word_win = 1;       // TEAM 12: vote over the last `win` runs (win <= need: the kit's "in a row")
  int   gest_win = 1;
  float awake = 6.0f;       // seconds the door stays awake after a visitor
};
static Settings S;

// SET name=value. Returns false if the name is unknown.
static bool settingsSet(const char *name, const char *val) {
  float v = atof(val);
  if (!strcmp(name, "word_hop")) S.word_hop = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "word_thr")) S.word_thr = v;
  else if (!strcmp(name, "word_need")) S.word_need = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "word_cool")) S.word_cool = v;
  else if (!strcmp(name, "gest_hop")) S.gest_hop = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "gest_thr")) S.gest_thr = v;
  else if (!strcmp(name, "gest_need")) S.gest_need = v < 1 ? 1 : (int)v;
  else if (!strcmp(name, "gest_cool")) S.gest_cool = v;
  else if (!strcmp(name, "awake")) S.awake = v;
  else if (!strcmp(name, "word_win")) S.word_win = v < 1 ? 1 : v > 16 ? 16 : (int)v;
  else if (!strcmp(name, "gest_win")) S.gest_win = v < 1 ? 1 : v > 16 ? 16 : (int)v;
  else return false;
  return true;
}

struct Detector {
  int ignoreA = -1, ignoreB = -1;    // classes that are never an event (_unknown/_silence, or idle)
  int hist[16]; int nh = 0, head = 0; // the last `win` votes: a class, or -1 for "nothing sure"
  float lastFire = -1e9f;
  // returns the class if this run of the model completes a detection, else -1
  int step(float t, const float *p, int n, float thr, int need, int win, float cool) {
    if (win < need) win = need;
    if (win > 16) win = 16;
    int k = 0;
    for (int i = 1; i < n; i++) if (p[i] > p[k]) k = i;
    int v = (k == ignoreA || k == ignoreB || p[k] < thr) ? -1 : k;
    hist[head] = v; head = (head + 1) % 16; if (nh < 16) nh++;
    if (v < 0) return -1;
    int votes = 0, m = nh < win ? nh : win;
    for (int j = 1; j <= m; j++) if (hist[(head - j + 16) % 16] == v) votes++;
    if (votes >= need && t - lastFire >= cool - 1e-3f) { lastFire = t; nh = 0; return v; }   // 1 ms tolerance: float rounding
    return -1;
  }
};

// actions, in the order the laptop knows them
enum Action { A_NONE = -1, A_VISITOR = 0, A_RING, A_MESSAGE, A_CANCEL, A_URGENT, A_DND };
static const char *ACTION_NAMES[] = {"visitor", "ring", "message", "cancel", "urgent", "dnd"};

// word classes:    0 on, 1 off, 2 stop, 3 go, 4 _unknown, 5 _silence
// gesture classes: 0 idle, 1 wave, 2 circle, 3 shake, 4 knock, 5 tilt
struct Door {
  float awakeUntil = -1.0f;
  int onWord(float t, int w) {
    if (t > awakeUntil + 1e-3f) return A_NONE;            // asleep: a passer-by, ignore
    int a = (w == 3) ? A_RING : (w == 0) ? A_MESSAGE : (w == 1 || w == 2) ? A_CANCEL : A_NONE;
    if (a != A_NONE) awakeUntil = -1.0f;                  // one command, then sleep
    return a;
  }
  int onGesture(float t, int g) {
    if (g == 1 || g == 4) { awakeUntil = t + S.awake; return A_VISITOR; }   // wave, knock
    if (g == 5) return A_DND;                                                // tilt
    if (t > awakeUntil + 1e-3f) return A_NONE;
    int a = (g == 2) ? A_MESSAGE : (g == 3) ? A_URGENT : A_NONE;
    if (a != A_NONE) awakeUntil = -1.0f;
    return a;
  }
};
