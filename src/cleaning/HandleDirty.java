package cleaning;

import java.util.HashSet;
import java.util.Set;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

public class HandleDirty {
    // Only deterministic row hygiene before splitting. Imputation must be fitted
    // within each training fold; arbitrary valid medical outliers are preserved.
    public Instances prepareForEvaluation(Instances input) {
        if (input.classIndex() < 0) throw new IllegalArgumentException("Set the target before cleaning.");
        Instances result = new Instances(input, 0);
        Set<String> seen = new HashSet<>();
        int missingLabels = 0;
        for (int i = 0; i < input.numInstances(); i++) {
            if (input.instance(i).classIsMissing()) { missingLabels++; continue; }
            String key = java.util.Arrays.toString(input.instance(i).toDoubleArray());
            if (seen.add(key)) result.add(input.instance(i));
        }
        System.out.println("Removed missing labels: " + missingLabels + "; exact duplicates: "
                + (input.numInstances() - missingLabels - result.numInstances()));
        return result;
    }

    // Descriptive clean-data export only, not the input to cross-validation.
    public Instances apply(Instances input) throws Exception {
        Instances data = prepareForEvaluation(input);
        ReplaceMissingValues filter = new ReplaceMissingValues();
        filter.setInputFormat(data);
        return Filter.useFilter(data, filter);
    }
}
