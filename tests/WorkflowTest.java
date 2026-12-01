import static org.junit.jupiter.api.Assertions.*;

import java.io.StringReader;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import classification.Classification;
import classification.ModelBundle;
import cleaning.HandleDirty;
import cleaning.RESAMPLEPROCESSING;
import cleaning.SMOTEPROCESSING;
import project.Load_data;
import weka.classifiers.meta.FilteredClassifier;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.filters.Filter;

class WorkflowTest {
    @TempDir Path temporary;

    private Instances data() throws Exception {
        StringBuilder arff = new StringBuilder("@relation test\n@attribute x numeric\n@attribute label {No,Yes}\n@attribute group {A,B}\n@data\n");
        for (int i = 0; i < 40; i++) arff.append(i).append(i % 2 == 0 ? ",No,A\n" : ",Yes,B\n");
        Instances data = new Instances(new StringReader(arff.toString()));
        Load_data.setTarget(data, "label");
        return data;
    }

    @Test void cleaningKeepsMissingPredictorsUntilTrainingAndRemovesDuplicateOrUnlabeledRows() throws Exception {
        Instances input = data();
        input.instance(0).setMissing(0);
        input.add(input.instance(1));
        input.instance(2).setClassMissing();
        Instances cleaned = new HandleDirty().prepareForEvaluation(input);
        assertEquals(39, cleaned.numInstances());
        assertTrue(cleaned.instance(0).isMissing(0));
        assertEquals(41, input.numInstances());
    }

    @Test void imputationUsesTrainingStatisticsEvenWithExtremeTestValues() throws Exception {
        Instances training = data();
        FilteredClassifier classifier = (FilteredClassifier) Classification.pipeline("NAIVEBAYES", 2);
        classifier.buildClassifier(training);
        Instances testing = new Instances(training, 0, 2);
        testing.instance(0).setMissing(0);
        testing.instance(1).setValue(0, 1000000);
        Instances transformed = Filter.useFilter(testing, classifier.getFilter());
        assertEquals(19.5, transformed.instance(0).value(0), 1e-9);
        assertEquals(2, transformed.numInstances());
    }

    @Test void allPipelinesEvaluateEveryRowWithNonLastTargetAndFewFeatures() throws Exception {
        Instances input = data();
        input.instance(0).setMissing(0);
        Classification experiment = new Classification(input);
        for (String method : Classification.METHODS) {
            var result = experiment.crossvalidate(method, 10);
            assertEquals(40, result.evaluation().numInstances());
            assertTrue(Double.isFinite(result.evaluation().pctCorrect()));
        }
        assertThrows(IllegalArgumentException.class, () -> experiment.crossvalidate("NAIVEBAYES", 1));
        assertThrows(IllegalArgumentException.class, () -> experiment.crossvalidate("NAIVEBAYES", 41));
    }

    @Test void resamplePercentageChangesOutputSize() throws Exception {
        RESAMPLEPROCESSING resample = new RESAMPLEPROCESSING(data());
        resample.applyRESAMPLE(50, 0.5);
        assertEquals(20, resample.getData().numInstances());
        assertThrows(IllegalArgumentException.class, () -> resample.applyRESAMPLE(50, 2));
    }

    @Test void smoteDependencyAndParametersWork() throws Exception {
        SMOTEPROCESSING smote = new SMOTEPROCESSING(data());
        smote.applySMOTE(100, 3);
        assertEquals(60, smote.getData().numInstances());
        assertThrows(IllegalArgumentException.class, () -> smote.applySMOTE(100, 100));
    }

    @Test void alignMapsNominalValuesAndAttributeOrderByName() throws Exception {
        Instances test = new Instances(new StringReader("@relation other\n@attribute group {B,A}\n@attribute label {Yes,No}\n@attribute x numeric\n@data\nB,Yes,7\n"));
        Instances aligned = Load_data.alignToHeader(test, data());
        assertEquals(1, aligned.classIndex());
        assertEquals("Yes", aligned.instance(0).stringValue(1));
        assertEquals("B", aligned.instance(0).stringValue(2));
        assertEquals(7, aligned.instance(0).value(0));
    }

    @Test void alignmentRejectsUnknownCategories() throws Exception {
        Instances test = new Instances(new StringReader("@relation other\n@attribute x numeric\n@attribute label {No,Yes}\n@attribute group {C}\n@data\n7,Yes,C\n"));
        assertThrows(IllegalArgumentException.class, () -> Load_data.alignToHeader(test, data()));
    }

    @Test void serializedPipelinesGiveIdenticalPredictionsIncludingMissingValues() throws Exception {
        Instances training = data();
        Instances testing = new Instances(training, 0, 2);
        testing.instance(0).setMissing(0);
        for (String method : Classification.METHODS) {
            ModelBundle model = new Classification(training).train(method);
            double[] before = model.classifier.distributionForInstance(testing.instance(0));
            Path file = temporary.resolve(method + ".model");
            SerializationHelper.write(file.toString(), model);
            ModelBundle loaded = (ModelBundle) SerializationHelper.read(file.toString());
            assertArrayEquals(before, loaded.classifier.distributionForInstance(testing.instance(0)), 1e-12);
            assertTrue(loaded.header.equalHeaders(training));
            // Prediction must not drop or resample rows, even in the balanced variant.
            for (var row : testing) assertEquals(2, loaded.classifier.distributionForInstance(row).length);
        }
    }
}
