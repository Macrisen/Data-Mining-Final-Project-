package classification;

import java.io.Serializable;
import weka.classifiers.Classifier;
import weka.core.Instances;

/** Persists the fitted preprocessing and original schema with the trained model. */
public class ModelBundle implements Serializable {
    private static final long serialVersionUID = 1L;
    public final Classifier classifier;
    public final Instances header;
    public ModelBundle(Classifier classifier, Instances data) {
        this.classifier = classifier;
        this.header = new Instances(data, 0);
    }
}
