package dev.nxnative.android;

import java.util.Locale;

/** The battery's signed net flow, using the Android fuel gauge and battery broadcast. */
final class BatteryTelemetry {
    private BatteryTelemetry() {}

    static String line(int microamps, int millivolts, int tempTenths, int level, String status, int plugged) {
        boolean currentKnown = microamps != Integer.MIN_VALUE;
        boolean voltageKnown = millivolts > 0;
        String watts = currentKnown && voltageKnown
                ? String.format(Locale.ROOT, "%+.3f", (double) microamps * millivolts / 1e9) : "NA";
        String temp = tempTenths == Integer.MIN_VALUE ? "NA" : String.format(Locale.ROOT, "%.1f", tempTenths / 10.0);
        return "[battery] current_uA=" + (currentKnown ? Integer.toString(microamps) : "NA")
                + " voltage_mV=" + (voltageKnown ? Integer.toString(millivolts) : "NA")
                + " net_battery_W=" + watts + " temp_C=" + temp
                + " level_pct=" + (level >= 0 ? Integer.toString(level) : "NA")
                + " status=" + status + " plugged=" + (plugged >= 0 ? Integer.toString(plugged) : "NA");
    }
}
