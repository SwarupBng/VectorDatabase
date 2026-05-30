package com.vectordb;

import com.vectordb.service.OllamaClient;
import com.vectordb.service.VectorDBService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.CommandLineRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class VectorDBApplication implements CommandLineRunner {

    @Autowired private VectorDBService db;
    @Autowired private OllamaClient    ollama;

    public static void main(String[] args) {
        SpringApplication.run(VectorDBApplication.class, args);
    }

    @Override
    public void run(String... args) {
        boolean ollamaUp = ollama.isAvailable();
        System.out.println("=== VectorDB Engine ===");
        System.out.println("http://localhost:8080");
        System.out.println(db.size() + " demo vectors | " + VectorDBService.DIMS
                + " dims | HNSW+KD-Tree+BruteForce");
        System.out.println("Ollama: " + (ollamaUp ? "ONLINE" : "OFFLINE (install from ollama.com)"));
        if (ollamaUp) System.out.println("  embed model: " + ollama.embedModel
                                       + "  gen model: " + ollama.genModel);
    }
}
