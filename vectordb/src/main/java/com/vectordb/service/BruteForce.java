package com.vectordb.service;

import com.vectordb.model.VectorItem;

import java.util.*;
import java.util.function.BiFunction;

public class BruteForce {

    private final List<VectorItem> items = new ArrayList<>();

    public void insert(VectorItem v) {
        items.add(v);
    }

    public List<float[]> knn(List<Float> q, int k, BiFunction<List<Float>, List<Float>, Float> dist) {
        List<float[]> r = new ArrayList<>(); // [distance, id]
        for (VectorItem v : items) {
            r.add(new float[]{dist.apply(q, v.emb), v.id});
        }
        r.sort(Comparator.comparingDouble(x -> x[0]));
        if (r.size() > k) r = r.subList(0, k);
        return r;
    }

    public void remove(int id) {
        items.removeIf(v -> v.id == id);
    }

    public List<VectorItem> getItems() {
        return items;
    }
}
