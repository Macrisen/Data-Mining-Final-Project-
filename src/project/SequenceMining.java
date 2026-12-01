package project;

import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Discretize;
import weka.associations.Apriori;

public class SequenceMining {

	public static void runApriori(Instances data) throws Exception {

        System.out.println("\n");
        System.out.println("Association rule mining - Apriori");

        data = new Instances(data);
        // Association rules cover all attributes, including a numeric former target.
        data.setClassIndex(-1);

        Discretize discretize = new Discretize(); 
        discretize.setBins(5);                   
        discretize.setInputFormat(data);

        Instances discData = Filter.useFilter(data, discretize);

        System.out.println("\nAfter Discretization\n");
        
        int N = 20;

        System.out.println("\nShowing first " + N + " instances:\n");

        for (int i = 0; i < Math.min(N, discData.numInstances()); i++) {
            System.out.println(discData.instance(i));
        };

        Apriori apriori = new Apriori();

        apriori.setNumRules(50); 
        
        apriori.setMinMetric(0.6); 

        apriori.setLowerBoundMinSupport(0.05); 

        // General association rules, not class-association or sequential patterns.


        apriori.buildAssociations(discData);

        System.out.println("\nApriori association rules");
        System.out.println(apriori.toString());
        
    }
}
