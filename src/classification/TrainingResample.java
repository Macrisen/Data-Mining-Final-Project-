package classification;

import weka.classifiers.SingleClassifierEnhancer;
import weka.classifiers.Classifier;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.instance.Resample;

/** Balances only the training batch; prediction rows are never resampled. */
public class TrainingResample extends SingleClassifierEnhancer {
    private static final long serialVersionUID = 1L;

    public TrainingResample(Classifier classifier) { setClassifier(classifier); }

    @Override public void buildClassifier(Instances data) throws Exception {
        getCapabilities().testWithFail(data);
        Resample filter = new Resample();
        filter.setBiasToUniformClass(1.0);
        filter.setSampleSizePercent(100);
        filter.setRandomSeed(1);
        filter.setNoReplacement(false);
        filter.setInputFormat(data);
        m_Classifier.buildClassifier(Filter.useFilter(data, filter));
    }

    @Override public double[] distributionForInstance(Instance instance) throws Exception {
        return m_Classifier.distributionForInstance(instance);
    }
}
