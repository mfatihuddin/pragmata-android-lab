package dev.nxnative.android;

/** Simulates capture-dialog events and the trailing events delivered to its parent editor. */
public final class PadCaptureJvmTest {
    private static void check(boolean pass, String name) { if (!pass) throw new AssertionError(name); }
    private static int down(PadCapture c, int key, int repeat, long time) {
        return c.key(1, key, true, false, repeat, false, time);
    }
    private static int up(PadCapture c, int key, long time) {
        return c.key(1, key, false, true, 0, false, time);
    }

    public static void main(String[] args) {
        PadCapture c = new PadCapture();
        c.begin();
        check(up(c, 96, 1) == 0, "release from opening the dialog");
        check(down(c, 101, 1, 2) == 0 && up(c, 101, 2) == 0, "held before capture");
        check(down(c, 188, 0, 3) == 0 && down(c, 188, 5, 3) == 0, "extra down and autorepeat");
        check(up(c, 188, 3) == 188, "one extra-button assignment");
        check(c.tail(1, 188, 3) && c.tail(1, 188, 3), "duplicate releases are consumed by the editor");
        check(!c.tail(2, 188, 3) && !c.tail(1, 188, 4), "another device and a fresh press are independent");

        c.begin();
        down(c, 110, 0, 5);
        down(c, 97, 0, 6);
        check(up(c, 110, 5) == 0 && up(c, 97, 6) == 0, "Home plus B is consumed as a chord");
        check(c.tail(1, 97, 6) && c.tail(1, 110, 5), "chord releases remain owned");
        down(c, 97, 0, 7);
        check(c.key(1, 97, false, true, 0, true, 7) == 0, "canceled release");
        down(c, 97, 0, 8);
        down(c, 97, 0, 9);
        check(up(c, 97, 8) == 0 && up(c, 97, 9) == 97, "fresh down after a missing release");
        check(!c.tail(1, 97, 10) && c.tail(1, 97, 8), "fresh navigation and a delayed release cannot erase capture ownership");
        c.begin();
        down(c, 97, 0, 10);
        c.begin();
        check(c.tail(1, 97, 10) && up(c, 97, 10) == 0, "cancel then reopen, release stays consumed");

        c.begin();
        check(c.motion(1, 0.7f, 0, 0, 0) == 0, "wait for the analog release");
        down(c, 104, 0, 11);
        check(c.motion(1, 0.49f, 0, 0, 0) == 0 && up(c, 104, 11) == 0, "digital and analog L2 are the same source");
        check(c.motion(1, 0, 0, 0, 0) == 104, "analog settles before selecting L2");
        check(c.motion(1, 0, 0, -1, -1) == 0 && c.motion(1, 0, 0, 0, 0) == 0, "diagonal is ambiguous");

        PadMap map = PadMap.defaults(0);
        int raw = PadMap.eventKey(0, 704);
        map.assign(PadMap.sourceOfKey(188), 4);
        map.assign(PadMap.sourceOfKey(raw), 5);
        String spec = map.spec();
        check(spec.contains("BUTTON_THUMBL=NONE") && spec.contains("BUTTON_THUMBR=NONE"), "old stick keys are replaced");
        check(spec.contains("BUTTON_1=LS") && spec.contains("SCANCODE_704=RS"), "extra and scan map to L3/R3");
        check(PadMap.parse(spec, 0).spec().equals(spec), "the new mappings survive save/reload");
        check(PadMap.parse("KEYCODE_66=LS,BUTTON_MODE=RS", 0).mappedKey(66)
                && PadMap.parse("KEYCODE_66=LS,BUTTON_MODE=RS", 0).mappedKey(110), "extra keyboard-like and mode codes");
        check(!PadMap.defaults(0).mappedKey(110) && PadMap.eventKey(106, 704) == 106, "keep default Home shortcut and known key priority");
        check(PadMap.source("BUTTON_17") < 0 && PadMap.source("KEYCODE_65536") < 0
                && PadMap.source("SCANCODE_0") < 0 && PadMap.eventKey(0, 0) == 0, "invalid and undelivered inputs cannot be assigned");
        System.out.println("ok");
    }
}
