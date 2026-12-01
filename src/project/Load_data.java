package project;

import java.io.File;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

public class Load_data {
    public Instances load(String filePath) throws Exception {
        File file = new File(filePath);
        if (!file.isFile()) throw new IllegalArgumentException("Input file not found: " + file.getAbsolutePath());
        Instances data = new DataSource(file.getAbsolutePath()).getDataSet();
        if (data == null || data.numAttributes() < 2 || data.numInstances() == 0)
            throw new IllegalArgumentException("Dataset must have rows and at least one feature plus a label.");
        System.out.println("Loaded: " + file.getAbsolutePath() + " (" + data.numInstances() + " rows, " + data.numAttributes() + " attributes)");
        return data;
    }

    public static void setTarget(Instances data, String name) {
        Attribute target = data.attribute(name);
        if (target == null) throw new IllegalArgumentException("Target attribute not found: " + name);
        if (!target.isNominal() || target.numValues() < 2)
            throw new IllegalArgumentException("Classification target must be nominal with at least two classes: " + name);
        data.setClassIndex(target.index());
        for (int i = 0; i < data.numAttributes(); i++) {
            if (!(data.attribute(i).isNumeric() || data.attribute(i).isNominal()))
                throw new IllegalArgumentException("Unsupported attribute type: " + data.attribute(i).name());
        }
    }

    // CSV loaders infer nominal value order independently. Map by names/values,
    // never copy nominal integer codes from a different dataset header.
    public static Instances alignToHeader(Instances source, Instances header) {
        if (source.numAttributes() != header.numAttributes())
            throw new IllegalArgumentException("Train/test attribute counts differ.");
        Instances result = new Instances(header, source.numInstances());
        for (int r = 0; r < source.numInstances(); r++) {
            double[] values = new double[header.numAttributes()];
            for (int c = 0; c < header.numAttributes(); c++) {
                Attribute target = header.attribute(c);
                Attribute original = source.attribute(target.name());
                if (original == null || original.type() != target.type())
                    throw new IllegalArgumentException("Missing or incompatible test attribute: " + target.name());
                if (source.instance(r).isMissing(original)) { values[c] = Double.NaN; continue; }
                if (target.isNominal()) {
                    String value = source.instance(r).stringValue(original);
                    int index = target.indexOfValue(value);
                    if (index < 0) throw new IllegalArgumentException("Unknown category '" + value + "' in " + target.name());
                    values[c] = index;
                } else values[c] = source.instance(r).value(original);
            }
            result.add(new DenseInstance(source.instance(r).weight(), values));
        }
        return result;
    }
}
