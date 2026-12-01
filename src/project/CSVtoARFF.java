package project;

public class CSVtoARFF {
    public static void main(String[] args) throws Exception {
        RuntimeConfig.configure();
        if (args.length != 2) throw new IllegalArgumentException("Usage: project.CSVtoARFF <input.csv> <output.arff>");
        new NewData().save(new Load_data().load(args[0]), args[1]);
    }
}
