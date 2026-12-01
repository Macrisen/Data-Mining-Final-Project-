package project;

import java.nio.file.Path;
import analysis.Analysis;
import cleaning.HandleDirty;
import weka.core.Instances;

/** Standalone descriptive cleaning. Use original raw data with Main1 for evaluation. */
public class Main {
    public static void main(String[] args) throws Exception {
        RuntimeConfig.configure();
        if (args.length < 2 || args.length > 3)
            throw new IllegalArgumentException("Usage: project.Main <input> <outputFolder> [targetName]");
        Instances data = new Load_data().load(args[0]);
        Load_data.setTarget(data, args.length == 3 ? args[2] : "Heart Disease Status");
        Analysis analyzer = new Analysis();
        analyzer.analyze(data, "Before cleaning");
        Instances cleaned = new HandleDirty().apply(data);
        analyzer.analyze(cleaned, "After cleaning (descriptive export only)");
        new NewData().save(cleaned, Path.of(args[1], "After_Cleaning.arff").toString());
        System.out.println("For unbiased evaluation, pass the ORIGINAL input to project.Main1.");
    }
}
