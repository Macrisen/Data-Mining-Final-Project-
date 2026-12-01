package cleaning;
import weka.core.Instances;
import weka.core.AttributeStats;
import weka.filters.supervised.instance.SMOTE;
import weka.filters.Filter;

public class SMOTEPROCESSING {
    private Instances data;

    public SMOTEPROCESSING(Instances data) {
        this.data = data;
    }

    public void applySMOTE(int percentage, int k) throws Exception {
            if (data.classIndex() == -1) {
                System.out.println("\nClass index not set. Automatically setting last attribute as class.");
                data.setClassIndex(data.numAttributes() - 1);
            }

            
            if (percentage <= 0 || k < 1)
                throw new IllegalArgumentException("SMOTE requires percentage > 0 and neighbors >= 1.");
            if (!data.classAttribute().isNominal())
                throw new IllegalArgumentException("SMOTE requires a nominal class.");
            int minority = Integer.MAX_VALUE;
            for (int count : data.attributeStats(data.classIndex()).nominalCounts)
                if (count > 0) minority = Math.min(minority, count);
            if (minority <= k || minority == Integer.MAX_VALUE)
                throw new IllegalArgumentException("SMOTE requires more minority examples than neighbors.");
            SMOTE smote = new SMOTE();
            smote.setPercentage(percentage);
            smote.setNearestNeighbors(k);
            smote.setRandomSeed(1);
            smote.setInputFormat(data);

            
            Instances newData = Filter.useFilter(data, smote);
            

            System.out.println("\nAfter SMOTE Class Distribution");
            AttributeStats classStats = newData.attributeStats(newData.classIndex());
            int[] counts = classStats.nominalCounts;

            for (int i = 0; i < counts.length; i++) {
                System.out.println(newData.classAttribute().value(i) + ": " + counts[i]);
            }

            this.data = newData;
    }

    public Instances getData() {
        return this.data;
    }
}
