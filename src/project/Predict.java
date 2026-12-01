package project;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import classification.ModelBundle;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.Utils;

/** Test input must retain the target column; use ? for unknown labels (ARFF). */
public class Predict {
    public static void main(String[] args) throws Exception {
        RuntimeConfig.configure();
        if (args.length != 3) throw new IllegalArgumentException("Usage: project.Predict <method.model> <input.arff|csv> <predictions.csv>");
        ModelBundle model = (ModelBundle) SerializationHelper.read(args[0]);
        Instances data = Load_data.alignToHeader(new Load_data().load(args[1]), model.header);
        StringBuilder csv = new StringBuilder("row,predicted_label,probability\n");
        for (int i = 0; i < data.numInstances(); i++) {
            double[] probabilities = model.classifier.distributionForInstance(data.instance(i));
            int prediction = Utils.maxIndex(probabilities);
            String label = data.classAttribute().value(prediction).replace("\"", "\"\"");
            csv.append(i + 1).append(",\"").append(label).append("\",").append(probabilities[prediction]).append('\n');
        }
        Path output = Path.of(args[2]).toAbsolutePath();
        Files.createDirectories(output.getParent());
        Files.writeString(output, csv, StandardCharsets.UTF_8);
        System.out.println("Predictions saved: " + output);
    }
}
