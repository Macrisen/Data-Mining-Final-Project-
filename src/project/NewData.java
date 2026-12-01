package project;

import java.nio.file.Files;
import java.nio.file.Path;
import weka.core.Instances;
import weka.core.converters.ArffSaver;

public class NewData {
    public void save(Instances data, String outputPath) throws Exception {
        Path path = Path.of(outputPath).toAbsolutePath();
        Files.createDirectories(path.getParent());
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(path.toFile());
        saver.writeBatch();
        System.out.println("Saved ARFF: " + path);
    }
}
