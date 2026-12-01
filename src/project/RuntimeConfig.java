package project;

import java.util.Locale;

/** Use bundled dependencies instead of scanning the user's Weka GUI packages. */
public final class RuntimeConfig {
    private RuntimeConfig() {}
    public static void configure() {
        Locale.setDefault(Locale.US);
        System.setProperty("weka.packageManager.loadPackages", "false");
        System.setProperty("weka.packageManager.offline", "true");
    }
}
