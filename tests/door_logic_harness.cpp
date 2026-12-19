// Host-side harness: runs the BOARD's door_logic.h (the real file) on probability streams from stdin.
// Built twice by tests/test_door_logic.py: once with our door_logic.h, once (-DKIT) with the kit's original.
//   stdin:  name=value ... END      (settings, as the board's SET command)
//           kind t p0 p1 p2 p3 p4 p5  (one model run; kind 0 = word, 1 = gesture)
//   stdout: kind t class action     (one line per detection; action -1 = none)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef KIT
#include KIT_HEADER
#else
#include "../doorbell_system/door_logic.h"
#endif

int main() {
  char tok[64];
  while (scanf("%63s", tok) == 1 && strcmp(tok, "END")) {
    char *eq = strchr(tok, '=');
    if (!eq) return 2;
    *eq = 0;
#ifdef KIT
    if (!strcmp(tok, "word_win") || !strcmp(tok, "gest_win")) continue;   // the kit has no vote
#endif
    if (!settingsSet(tok, eq + 1)) return 3;
  }
  Detector wd, gd; wd.ignoreA = 4; wd.ignoreB = 5; gd.ignoreA = 0;
  Door door;
  int kind; float t, p[6];
  while (scanf("%d %f %f %f %f %f %f %f", &kind, &t, &p[0], &p[1], &p[2], &p[3], &p[4], &p[5]) == 8) {
#ifdef KIT
    int cls = kind == 0 ? wd.step(t, p, 6, S.word_thr, S.word_need, S.word_cool)
                        : gd.step(t, p, 6, S.gest_thr, S.gest_need, S.gest_cool);
#else
    int cls = kind == 0 ? wd.step(t, p, 6, S.word_thr, S.word_need, S.word_win, S.word_cool)
                        : gd.step(t, p, 6, S.gest_thr, S.gest_need, S.gest_win, S.gest_cool);
#endif
    if (cls < 0) continue;
    int a = kind == 0 ? door.onWord(t, cls) : door.onGesture(t, cls);
    printf("%d %.3f %d %d\n", kind, t, cls, a);
  }
  return 0;
}
