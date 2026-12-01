package project;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import analysis.Analysis;
import classification.Classification;
import classification.ModelBundle;
import cleaning.HandleDirty;
import weka.core.Instances;
import weka.core.SerializationHelper;

/** Full experiment: raw input -> fold-local preprocessing -> CV -> final models. */
public class Main1 {
    public static void main(String[] args) throws Exception {
        RuntimeConfig.configure();
        if (args.length < 2 || args.length > 4)
            throw new IllegalArgumentException("Usage: project.Main1 <rawTrain.csv|arff> <outputFolder> [test.csv|arff|-] [targetName]");
        Path output = Path.of(args[1]).toAbsolutePath();
        Files.createDirectories(output);
        String target = args.length == 4 ? args[3] : "Heart Disease Status";
        Load_data loader = new Load_data();
        Instances raw = loader.load(args[0]);
        Load_data.setTarget(raw, target);
        Instances data = new HandleDirty().prepareForEvaluation(raw);
        String analysis = new Analysis().describe(raw, "Raw input")
                + new Analysis().describe(data, "After deterministic row cleaning; missing predictors fitted in each fold");
        Files.writeString(output.resolve("analysis.txt"), analysis, StandardCharsets.UTF_8);
        System.out.print(analysis);
        // Preserve missing values in ARFF for evaluation. Do NOT globally impute or balance.
        Path arff = output.resolve("training.arff");
        new NewData().save(data, arff.toString());
        data = loader.load(arff.toString());
        Load_data.setTarget(data, target);
        Instances testing = null;
        if (args.length >= 3 && !args[2].equals("-")) {
            testing = Load_data.alignToHeader(loader.load(args[2]), data);
            rejectOverlap(data, testing);
        }
        Classification experiment = new Classification(data);
        StringBuilder summary = new StringBuilder("method,cv_accuracy_percent,weighted_precision,weighted_recall,weighted_f1,weighted_auc,balanced_accuracy,macro_f1_zero,cv_build_ms,cv_prediction_ms,final_build_ms\n");
        for (String method : Classification.METHODS) {
            System.out.println("\n" + method + ": stratified 10-fold CV (seed=1)");
            Classification.Result result = experiment.crossvalidate(method, 10);
            String report = "Method: " + method + "\nStratified 10-fold CV; seed=1.\n"
                    + "All learned preprocessing and balancing are fitted on training folds only.\n"
                    + result.describe();
            long start = System.nanoTime();
            ModelBundle model = experiment.train(method);
            double finalBuildMs = (System.nanoTime() - start) / 1e6;
            SerializationHelper.write(output.resolve(method + ".model").toString(), model);
            report += String.format(Locale.ROOT, "Final model build on all training rows: %.3f ms\n", finalBuildMs);
            if (testing != null) report += "\nIndependent test evaluation\n" + experiment.evaluate(model, testing).describe();
            Files.writeString(output.resolve(method + "_evaluation.txt"), report, StandardCharsets.UTF_8);
            System.out.print(report);
            var e = result.evaluation();
            summary.append(String.format(Locale.ROOT, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f%n",
                    method, e.pctCorrect(), e.weightedPrecision(), e.weightedRecall(), e.weightedFMeasure(),
                    e.weightedAreaUnderROC(), result.balancedAccuracy(), result.macroF1(), result.buildMs(), result.predictionMs(), finalBuildMs));
        }
        Files.writeString(output.resolve("comparison.csv"), summary, StandardCharsets.UTF_8);
        System.out.println("Results and reusable models saved in " + output);
    }

    private static void rejectOverlap(Instances train, Instances test) {
        java.util.Set<String> rows = new java.util.HashSet<>();
        for (var row : train) rows.add(java.util.Arrays.toString(row.toDoubleArray()));
        for (var row : test) if (rows.contains(java.util.Arrays.toString(row.toDoubleArray())))
            throw new IllegalArgumentException("Independent test contains an exact training row. Supply a disjoint test file.");
    }
}
