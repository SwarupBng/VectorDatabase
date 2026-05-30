package com.vectordb.service;

import com.vectordb.distance.DistanceFunctions;
import com.vectordb.model.VectorItem;
import org.springframework.stereotype.Service;

import java.util.*;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.BiFunction;

@Service
public class VectorDBService {

    public static final int DIMS = 16;

    private final Map<Integer, VectorItem> store = new LinkedHashMap<>();
    private final BruteForce bf  = new BruteForce();
    private final KDTree     kdt = new KDTree(DIMS);
    private final HNSW       hnsw = new HNSW(16, 200);
    private final ReentrantLock mu = new ReentrantLock();
    private int nextId = 1;

    public VectorDBService() {
        loadDemo();
    }

    // ── Insert ──────────────────────────────────────────────────────

    public int insert(String meta, String cat, List<Float> emb,
                      BiFunction<List<Float>, List<Float>, Float> dist) {
        mu.lock();
        try {
            VectorItem v = new VectorItem(nextId++, meta, cat, emb);
            store.put(v.id, v);
            bf.insert(v); kdt.insert(v); hnsw.insert(v, dist);
            return v.id;
        } finally { mu.unlock(); }
    }

    // ── Remove ──────────────────────────────────────────────────────

    public boolean remove(int id) {
        mu.lock();
        try {
            if (!store.containsKey(id)) return false;
            store.remove(id); bf.remove(id); hnsw.remove(id);
            kdt.rebuild(new ArrayList<>(store.values()));
            return true;
        } finally { mu.unlock(); }
    }

    // ── Search ──────────────────────────────────────────────────────

    public static class Hit {
        public int id; public String meta, cat; public List<Float> emb; public float dist;
        public Hit(int id, String meta, String cat, List<Float> emb, float dist) {
            this.id = id; this.meta = meta; this.cat = cat; this.emb = emb; this.dist = dist;
        }
    }

    public static class SearchOut {
        public List<Hit> hits; public long us; public String algo, metric;
    }

    public SearchOut search(List<Float> q, int k, String metric, String algo) {
        mu.lock();
        try {
            var dfn = DistanceFunctions.get(metric);
            long t0 = System.nanoTime();

            List<float[]> raw;
            if      ("bruteforce".equals(algo)) raw = bf.knn(q, k, dfn);
            else if ("kdtree".equals(algo))     raw = kdt.knn(q, k, dfn);
            else                                raw = hnsw.knn(q, k, 50, dfn);

            long us = (System.nanoTime() - t0) / 1000;

            SearchOut out = new SearchOut();
            out.us = us; out.algo = algo; out.metric = metric;
            out.hits = new ArrayList<>();
            for (float[] pair : raw) {
                float d = pair[0]; int id = (int) pair[1];
                VectorItem v = store.get(id);
                if (v != null) out.hits.add(new Hit(id, v.metadata, v.category, v.emb, d));
            }
            return out;
        } finally { mu.unlock(); }
    }

    // ── Benchmark ───────────────────────────────────────────────────

    public static class BenchOut { public long bfUs, kdUs, hnswUs; public int n; }

    public BenchOut benchmark(List<Float> q, int k, String metric) {
        mu.lock();
        try {
            var dfn = DistanceFunctions.get(metric);
            BenchOut b = new BenchOut();
            b.n = store.size();

            long t; List<Float> qq = q;
            t = System.nanoTime(); bf.knn(qq, k, dfn);   b.bfUs   = (System.nanoTime() - t) / 1000;
            t = System.nanoTime(); kdt.knn(qq, k, dfn);  b.kdUs   = (System.nanoTime() - t) / 1000;
            t = System.nanoTime(); hnsw.knn(qq, k, 50, dfn); b.hnswUs = (System.nanoTime() - t) / 1000;
            return b;
        } finally { mu.unlock(); }
    }

    // ── All items ───────────────────────────────────────────────────

    public List<VectorItem> all() {
        mu.lock();
        try { return new ArrayList<>(store.values()); }
        finally { mu.unlock(); }
    }

    // ── HNSW info ───────────────────────────────────────────────────

    public HNSW.GraphInfo hnswInfo() {
        mu.lock();
        try { return hnsw.getInfo(); }
        finally { mu.unlock(); }
    }

    public int size() {
        mu.lock();
        try { return store.size(); }
        finally { mu.unlock(); }
    }

    // ── Demo data (16D categorical vectors) ─────────────────────────

    private void loadDemo() {
        var dist = DistanceFunctions.get("cosine");
        // Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
        ins("Linked List: nodes connected by pointers", "cs",
            0.90f,0.85f,0.72f,0.68f,0.12f,0.08f,0.15f,0.10f,0.05f,0.08f,0.06f,0.09f,0.07f,0.11f,0.08f,0.06f);
        ins("Binary Search Tree: O(log n) search and insert", "cs",
            0.88f,0.82f,0.78f,0.74f,0.15f,0.10f,0.08f,0.12f,0.06f,0.07f,0.08f,0.05f,0.09f,0.06f,0.07f,0.10f);
        ins("Dynamic Programming: memoization overlapping subproblems", "cs",
            0.82f,0.76f,0.88f,0.80f,0.20f,0.18f,0.12f,0.09f,0.07f,0.06f,0.08f,0.07f,0.08f,0.09f,0.06f,0.07f);
        ins("Graph BFS and DFS: breadth and depth first traversal", "cs",
            0.85f,0.80f,0.75f,0.82f,0.18f,0.14f,0.10f,0.08f,0.06f,0.09f,0.07f,0.06f,0.10f,0.08f,0.09f,0.07f);
        ins("Hash Table: O(1) lookup with collision chaining", "cs",
            0.87f,0.78f,0.70f,0.76f,0.13f,0.11f,0.09f,0.14f,0.08f,0.07f,0.06f,0.08f,0.07f,0.10f,0.08f,0.09f);
        ins("Calculus: derivatives integrals and limits", "math",
            0.12f,0.15f,0.18f,0.10f,0.91f,0.86f,0.78f,0.72f,0.08f,0.06f,0.07f,0.09f,0.07f,0.08f,0.06f,0.10f);
        ins("Linear Algebra: matrices eigenvalues eigenvectors", "math",
            0.20f,0.18f,0.15f,0.12f,0.88f,0.90f,0.82f,0.76f,0.09f,0.07f,0.08f,0.06f,0.10f,0.07f,0.08f,0.09f);
        ins("Probability: distributions random variables Bayes theorem", "math",
            0.15f,0.12f,0.20f,0.18f,0.84f,0.80f,0.88f,0.82f,0.07f,0.08f,0.06f,0.10f,0.09f,0.06f,0.09f,0.08f);
        ins("Number Theory: primes modular arithmetic RSA cryptography", "math",
            0.22f,0.16f,0.14f,0.20f,0.80f,0.85f,0.76f,0.90f,0.08f,0.09f,0.07f,0.06f,0.08f,0.10f,0.07f,0.06f);
        ins("Combinatorics: permutations combinations generating functions", "math",
            0.18f,0.20f,0.16f,0.14f,0.86f,0.78f,0.84f,0.80f,0.06f,0.07f,0.09f,0.08f,0.06f,0.09f,0.10f,0.07f);
        ins("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
            0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.90f,0.86f,0.78f,0.72f,0.08f,0.06f,0.09f,0.07f);
        ins("Sushi: vinegared rice raw fish and nori rolls", "food",
            0.06f,0.08f,0.07f,0.09f,0.09f,0.06f,0.08f,0.07f,0.86f,0.90f,0.82f,0.76f,0.07f,0.09f,0.06f,0.08f);
        ins("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
            0.09f,0.07f,0.06f,0.08f,0.08f,0.09f,0.07f,0.06f,0.82f,0.78f,0.90f,0.84f,0.09f,0.07f,0.08f,0.06f);
        ins("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
            0.07f,0.09f,0.08f,0.06f,0.06f,0.07f,0.09f,0.08f,0.78f,0.82f,0.86f,0.90f,0.06f,0.08f,0.07f,0.09f);
        ins("Croissant: laminated pastry with buttery flaky layers", "food",
            0.06f,0.07f,0.10f,0.09f,0.10f,0.06f,0.07f,0.10f,0.85f,0.80f,0.76f,0.82f,0.09f,0.07f,0.10f,0.06f);
        ins("Basketball: fast-paced shooting dribbling slam dunks", "sports",
            0.09f,0.07f,0.08f,0.10f,0.08f,0.09f,0.07f,0.06f,0.08f,0.07f,0.09f,0.06f,0.91f,0.85f,0.78f,0.72f);
        ins("Football: tackles touchdowns field goals and strategy", "sports",
            0.07f,0.09f,0.06f,0.08f,0.09f,0.07f,0.10f,0.08f,0.07f,0.09f,0.08f,0.07f,0.87f,0.89f,0.82f,0.76f);
        ins("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
            0.08f,0.06f,0.09f,0.07f,0.07f,0.08f,0.06f,0.09f,0.09f,0.06f,0.07f,0.08f,0.83f,0.80f,0.88f,0.82f);
        ins("Chess: openings endgames tactics strategic board game", "sports",
            0.25f,0.20f,0.22f,0.18f,0.22f,0.18f,0.20f,0.15f,0.06f,0.08f,0.07f,0.09f,0.80f,0.84f,0.78f,0.90f);
        ins("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
            0.06f,0.08f,0.07f,0.09f,0.08f,0.06f,0.09f,0.07f,0.10f,0.08f,0.06f,0.07f,0.85f,0.82f,0.86f,0.80f);
    }

    private void ins(String meta, String cat, float... vals) {
        List<Float> emb = new ArrayList<>();
        for (float v : vals) emb.add(v);
        insert(meta, cat, emb, DistanceFunctions.get("cosine"));
    }
}
