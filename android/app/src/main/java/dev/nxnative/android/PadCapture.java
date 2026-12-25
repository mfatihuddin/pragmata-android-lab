package dev.nxnative.android;

import java.util.HashMap;
import java.util.Map;

/** Captures one controller gesture. A chord has no single source, so it is consumed without changing the mapping. */
final class PadCapture {
    private record Button(int device, int key) {}
    private static final int[] AXIS_KEYS = {104, 105, 21, 22, 19, 20};

    private final Map<Button, Long> keys = new HashMap<>();
    private final Map<Button, Long> consumed = new HashMap<>();
    private final Map<Integer, Integer> axes = new HashMap<>();
    private Button candidate;
    private boolean ambiguous;

    void begin() {
        keys.clear();
        axes.clear();
        candidate = null;
        ambiguous = false;
    }

    /** An editor window also consumes the tail of events first seen by its capture dialog. */
    boolean tail(int device, int key, long downTime) {
        Button button = new Button(device, key);
        Long time = consumed.get(button);
        return time != null && downTime <= time;
    }

    int key(int device, int key, boolean down, boolean up, int repeat, boolean canceled, long downTime) {
        Button button = new Button(device, key);
        consumed.merge(button, downTime, Math::max);
        if (down && repeat == 0) {
            keys.put(button, downTime);
            add(button);
        } else if (up) {
            Long started = keys.get(button);
            if (started != null && started == downTime) {
                keys.remove(button);
                ambiguous |= canceled;
                return pick();
            }
        }
        return 0;
    }

    int motion(int device, float leftTrigger, float rightTrigger, float x, float y) {
        int old = axes.getOrDefault(device, 0);
        int now = 0;
        float[] values = {leftTrigger, rightTrigger, -x, x, -y, y};
        for (int i = 0; i < AXIS_KEYS.length; i++) {
            int bit = 1 << i;
            if (values[i] > ((old & bit) == 0 ? 0.5f : 0.4f)) {
                now |= bit;
                if ((old & bit) == 0) add(new Button(device, AXIS_KEYS[i]));
            }
        }
        if (now == 0) axes.remove(device); else axes.put(device, now);
        return pick();
    }

    private void add(Button button) {
        if (candidate == null) candidate = button;
        else if (!candidate.equals(button)) ambiguous = true;
    }

    private int pick() {
        if (!keys.isEmpty() || !axes.isEmpty() || candidate == null) return 0;
        int key = ambiguous ? 0 : candidate.key();
        candidate = null;
        ambiguous = false;
        return key;
    }
}
