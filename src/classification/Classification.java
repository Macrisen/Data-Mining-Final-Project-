package classification;

import java.util.Locale;
import java.util.Random;
import project.FeatureSelection;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

public class Classification {
    public static final String[] METHODS = {"NAIVEBAYES", "RANDOMFOREST", "RANDOMFOREST_SELECTED_BALANCED"};
    private final Instances data;

    public Classification(Instances data) {
        if (data.classIndex() < 0 || !data.classAttribute().isNominal())
            throw new IllegalArgumentException("Set a nominal target before classification.");
        this.data = new Instances(data);
        this.data.deleteWithMissingClass();
    }

    public static Classifier pipeline(String method, int featureCount) {
        Classifier base;
        if (method.equals("NAIVEBAYES")) base = new NaiveBayes();
        else if (method.equals("RANDOMFOREST") || method.equals("RANDOMFOREST_SELECTED_BALANCED")) {
            RandomForest forest = new RandomForest();
            forest.setNumIterations(100);
            forest.setSeed(1);
            base = forest;
        } else throw new IllegalArgumentException("Unknown method: " + method);
        boolean improve = method.equals("RANDOMFOREST_SELECTED_BALANCED");
        MultiFilter filters = new MultiFilter();
        filters.setFilters(improve
                ? new Filter[]{new ReplaceMissingValues(), FeatureSelection.create(featureCount)}
                : new Filter[]{new ReplaceMissingValues()});
        FilteredClassifier classifier = new FilteredClassifier();
        classifier.setFilter(filters);
        classifier.setClassifier(improve ? new TrainingResample(base) : base);
        return classifier;
    }

    public record Result(Evaluation evaluation, double buildMs, double predictionMs) {
        public double balancedAccuracy() {
            double sum = 0;
            int classes = 0;
            for (int i = 0; i < evaluation.getHeader().numClasses(); i++) {
                double recall = evaluation.recall(i);
                if (Double.isFinite(recall)) { sum += recall; classes++; }
            }
            return classes == 0 ? Double.NaN : sum / classes;
        }

        public double macroF1() {
            double[][] matrix = evaluation.confusionMatrix();
            double sum = 0;
            for (int i = 0; i < matrix.length; i++) {
                double actual = 0, predicted = 0;
                for (int j = 0; j < matrix.length; j++) { actual += matrix[i][j]; predicted += matrix[j][i]; }
                sum += actual + predicted == 0 ? 0 : 2 * matrix[i][i] / (actual + predicted);
            }
            return sum / matrix.length;
        }

        public String describe() throws Exception {
            StringBuilder result = new StringBuilder(evaluation.toSummaryString("\nEvaluation\n", false));
            result.append(evaluation.toMatrixString("Confusion matrix\n"));
            result.append(evaluation.toClassDetailsString("Per-class metrics\n"));
            result.append(String.format(Locale.ROOT, "Balanced accuracy: %.6f; macro F1 (zero for zero denominator): %.6f\n", balancedAccuracy(), macroF1()));
            result.append("Weka '?' / CSV NaN means an undefined metric (e.g. no predicted positives).\n");
            result.append(String.format(Locale.ROOT, "Build time: %.3f ms; prediction time: %.3f ms\n", buildMs, predictionMs));
            return result.toString();
        }
    }

    public Result crossvalidate(String method, int folds) throws Exception {
        if (folds < 2 || folds > data.numInstances())
            throw new IllegalArgumentException("Folds must be between 2 and the number of labeled rows.");
        for (int count : data.attributeStats(data.classIndex()).nominalCounts)
            if (count < folds) throw new IllegalArgumentException("Each target class needs at least " + folds + " rows for stratified evaluation.");
        Instances randomized = new Instances(data);
        randomized.randomize(new Random(1));
        randomized.stratify(folds);
        Evaluation evaluation = new Evaluation(randomized);
        long build = 0, predict = 0;
        for (int fold = 0; fold < folds; fold++) {
            Instances training = randomized.trainCV(folds, fold);
            Instances testing = randomized.testCV(folds, fold);
            Classifier classifier = pipeline(method, data.numAttributes() - 1);
            long start = System.nanoTime();
            classifier.buildClassifier(training);
            build += System.nanoTime() - start;
            evaluation.setPriors(training);
            start = System.nanoTime();
            evaluation.evaluateModel(classifier, testing);
            predict += System.nanoTime() - start;
        }
        return new Result(evaluation, build / 1e6, predict / 1e6);
    }

    public ModelBundle train(String method) throws Exception {
        Classifier classifier = pipeline(method, data.numAttributes() - 1);
        classifier.buildClassifier(data);
        return new ModelBundle(classifier, data);
    }

    public Result evaluate(ModelBundle model, Instances testing) throws Exception {
        Instances labeled = new Instances(testing);
        labeled.deleteWithMissingClass();
        if (labeled.numInstances() == 0) throw new IllegalArgumentException("Test evaluation requires known labels.");
        Evaluation evaluation = new Evaluation(data);
        long start = System.nanoTime();
        evaluation.evaluateModel(model.classifier, labeled);
        return new Result(evaluation, 0, (System.nanoTime() - start) / 1e6);
    }
}
