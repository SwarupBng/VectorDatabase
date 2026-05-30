package com.vectordb.service;

import com.vectordb.distance.DistanceFunctions;
import com.vectordb.model.DocItem;
import com.vectordb.model.VectorItem;
import org.springframework.stereotype.Service;

import java.util.*;
import java.util.concurrent.locks.ReentrantLock;

@Service
public class DocumentDBService {

    private final Map<Integer, DocItem> store = new LinkedHashMap<>();
    private final HNSW       hnsw = new HNSW(16, 200);
    private final BruteForce bf   = new BruteForce();
    private final ReentrantLock mu = new ReentrantLock();
    private int nextId = 1;
    private int dims   = 0;

    public int insert(String title, String text, List<Float> emb) {
        mu.lock();
        try {
            if (dims == 0) dims = emb.size();
            DocItem item = new DocItem(nextId++, title, text, emb);
            store.put(item.id, item);
            VectorItem vi = new VectorItem(item.id, title, "doc", emb);
            hnsw.insert(vi, DistanceFunctions::cosine);
            bf.insert(vi);
            return item.id;
        } finally { mu.unlock(); }
    }

    public List<float[]> searchRaw(List<Float> q, int k) {
        mu.lock();
        try {
            if (store.isEmpty()) return Collections.emptyList();
            return (store.size() < 10)
                ? bf.knn(q, k, DistanceFunctions::cosine)
                : hnsw.knn(q, k, 50, DistanceFunctions::cosine);
        } finally { mu.unlock(); }
    }

    public List<Map.Entry<Float, DocItem>> search(List<Float> q, int k, float maxDist) {
        List<float[]> raw = searchRaw(q, k);
        List<Map.Entry<Float, DocItem>> out = new ArrayList<>();
        mu.lock();
        try {
            for (float[] pair : raw) {
                float d = pair[0]; int id = (int) pair[1];
                if (store.containsKey(id) && d <= maxDist)
                    out.add(Map.entry(d, store.get(id)));
            }
        } finally { mu.unlock(); }
        return out;
    }

    public boolean remove(int id) {
        mu.lock();
        try {
            if (!store.containsKey(id)) return false;
            store.remove(id); hnsw.remove(id); bf.remove(id);
            return true;
        } finally { mu.unlock(); }
    }

    public List<DocItem> all() {
        mu.lock();
        try { return new ArrayList<>(store.values()); }
        finally { mu.unlock(); }
    }

    public int size() {
        mu.lock();
        try { return store.size(); }
        finally { mu.unlock(); }
    }

    public int getDims() { return dims; }
}
