package project;

import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.attribute.AttributeSelection;

public class FeatureSelection {
    public static AttributeSelection create(int featureCount) {
        if (featureCount < 1) throw new IllegalArgumentException("At least one feature is required.");
        AttributeSelection filter = new AttributeSelection();
        Ranker ranker = new Ranker();
        ranker.setNumToSelect(Math.min(11, featureCount));
        filter.setEvaluator(new InfoGainAttributeEval());
        filter.setSearch(ranker);
        return filter;
    }

    public static Instances Feature_Selection(Instances data) throws Exception {
        if (data.classIndex() < 0) throw new IllegalArgumentException("Set the target before feature selection.");
        AttributeSelection filter = create(data.numAttributes() - 1);
        filter.setInputFormat(data);
        return Filter.useFilter(data, filter);
    }
}
