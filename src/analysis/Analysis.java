package analysis;

import java.util.Locale;
import weka.core.AttributeStats;
import weka.core.Instances;

public class Analysis {
    public void analyze(Instances data) { analyze(data, "Dataset analysis"); }

    public void analyze(Instances data, String heading) {
        System.out.println(describe(data, heading));
    }

    public String describe(Instances data, String heading) {
        StringBuilder result = new StringBuilder("\n" + heading + "\nRows: " + data.numInstances()
                + "; attributes: " + data.numAttributes() + "\n");
        for (int i = 0; i < data.numAttributes(); i++) {
            AttributeStats stats = data.attributeStats(i);
            result.append(data.attribute(i).name()).append(": ")
                    .append(data.attribute(i).isNumeric() ? "numeric" : "nominal")
                    .append(", missing=").append(stats.missingCount)
                    .append(", distinct=").append(stats.distinctCount);
            if (data.attribute(i).isNumeric() && stats.numericStats != null)
                result.append(String.format(Locale.ROOT, ", min=%.4f, max=%.4f, mean=%.4f",
                        stats.numericStats.min, stats.numericStats.max, stats.numericStats.mean));
            result.append('\n');
        }
        if (data.classIndex() >= 0 && data.classAttribute().isNominal()) {
            result.append("Target: ").append(data.classAttribute().name()).append('\n');
            int[] counts = data.attributeStats(data.classIndex()).nominalCounts;
            for (int i = 0; i < counts.length; i++)
                result.append(data.classAttribute().value(i)).append(": ").append(counts[i]).append('\n');
        }
        return result.toString();
    }
}
