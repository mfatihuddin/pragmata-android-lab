package dev.nxnative.android;

import java.util.HashMap;
import java.util.Map;

/** Recognizes configured chords on one physical controller and delivers a single virtual button mask. */
final class PadChordInput {
    static final long WINDOW_MS = 140;
    private static final long NONE = Long.MAX_VALUE;

    interface Sink {
        void key(int device, int key, boolean down);
        void chord(int device, int buttons);
    }

    private static final class Key {
        final int code;
        long due = NONE, downTime;
        boolean held, sent;

        Key(int code) { this.code = code; }
    }

    private static final class Gesture {
        final Key first, second;
        final int buttons;
        boolean active, locked;   // Once matched, both keys belong to the chord until both have been released.

        Gesture(PadChordMap.Chord chord) {
            first = new Key(chord.first());
            second = new Key(chord.second());
            buttons = chord.buttons();
        }
    }

    private static final class Device {
        final Map<PadChordMap.Chord, Gesture> gestures = new HashMap<>();
        int buttons;
    }

    private final Sink sink;
    private final Map<Integer, Device> devices = new HashMap<>();

    PadChordInput(Sink sink) { this.sink = sink; }

    void key(int device, PadChordMap.Chord chord, int code, boolean down, int repeat, boolean canceled,
             long downTime, long eventTime) {
        if (down && (repeat != 0 || canceled)) return;
        Device state = devices.get(device);
        if (state == null) {
            if (!down) return;
            state = new Device();
            devices.put(device, state);
        }
        Gesture g = state.gestures.get(chord);
        if (g == null) {
            if (!down) return;
            g = new Gesture(chord);
            state.gestures.put(chord, g);
        }
        Key key = g.first.code == code ? g.first : g.second;
        Key pair = key == g.first ? g.second : g.first;
        if (down) {
            if (key.held) return;
            key.held = true;
            key.downTime = downTime;
            if (g.locked) return;
            if (pair.held && !pair.sent && eventTime <= pair.due) {
                g.active = g.locked = true;
                pair.due = NONE;
                publish(device, state);
            } else {
                key.due = eventTime + WINDOW_MS;
            }
            return;
        }
        if (!key.held || key.downTime != downTime) return;
        key.held = false;
        if (g.locked) {
            if (g.active) {
                g.active = false;
                publish(device, state);
            }
            g.locked = pair.held;
        } else {
            // The host latches rising edges for short taps, even when both events arrive between polls.
            if (!canceled && !key.sent) press(device, key);
            release(device, key);
        }
    }

    private void publish(int device, Device state) {
        int buttons = 0;
        for (Gesture gesture : state.gestures.values()) if (gesture.active) buttons |= gesture.buttons;
        if (buttons != state.buttons) {
            state.buttons = buttons;
            sink.chord(device, buttons);
        }
    }

    private void press(int device, Key key) {
        key.due = NONE;
        key.sent = true;
        sink.key(device, key.code, true);
    }

    private void release(int device, Key key) {
        key.due = NONE;
        if (!key.sent) return;
        key.sent = false;
        sink.key(device, key.code, false);
    }

    private void advanceKey(int device, Key key, long now) {
        if (key.due > now) return;
        press(device, key);
    }

    /** Flushes elapsed decisions and returns the next deadline, or -1. */
    long advance(long now) {
        long next = NONE;
        for (var entry : devices.entrySet()) {
            int device = entry.getKey();
            for (Gesture gesture : entry.getValue().gestures.values()) {
                advanceKey(device, gesture.first, now);
                advanceKey(device, gesture.second, now);
                next = Math.min(next, Math.min(gesture.first.due, gesture.second.due));
            }
        }
        return next == NONE ? -1 : next;
    }

    void clear() {
        for (var entry : devices.entrySet()) releaseDevice(entry.getKey(), entry.getValue());
        devices.clear();
    }

    void clear(int device) {
        Device state = devices.remove(device);
        if (state != null) releaseDevice(device, state);
    }

    private void releaseDevice(int device, Device state) {
        for (Gesture gesture : state.gestures.values()) {
            release(device, gesture.first);
            release(device, gesture.second);
        }
        if (state.buttons != 0) sink.chord(device, 0);
    }

    /** The host drops all input for a removed device. Discard its Java state without reconnecting it. */
    void removed(int device) { devices.remove(device); }
}
