package com.vectordb.service;

import com.vectordb.model.VectorItem;

import java.util.*;
import java.util.function.BiFunction;

public class KDTree {

    private static class KDNode {
        VectorItem item;
        KDNode left, right;
        KDNode(VectorItem item) { this.item = item; }
    }

    private KDNode root;
    private final int dims;

    public KDTree(int dims) {
        this.dims = dims;
    }

    public void insert(VectorItem v) {
        root = ins(root, v, 0);
    }

    private KDNode ins(KDNode n, VectorItem v, int d) {
        if (n == null) return new KDNode(v);
        int ax = d % dims;
        if (v.emb.get(ax) < n.item.emb.get(ax)) n.left  = ins(n.left,  v, d + 1);
        else                                       n.right = ins(n.right, v, d + 1);
        return n;
    }

    public List<float[]> knn(List<Float> q, int k, BiFunction<List<Float>, List<Float>, Float> dist) {
        // max-heap: largest distance at top, so we can prune
        PriorityQueue<float[]> heap = new PriorityQueue<>(
            (a, b) -> Float.compare(b[0], a[0])
        );
        knn(root, q, k, 0, dist, heap);
        List<float[]> r = new ArrayList<>(heap);
        r.sort(Comparator.comparingDouble(x -> x[0]));
        return r;
    }

    private void knn(KDNode n, List<Float> q, int k, int d,
                     BiFunction<List<Float>, List<Float>, Float> dist,
                     PriorityQueue<float[]> heap) {
        if (n == null) return;
        float dn = dist.apply(q, n.item.emb);
        if (heap.size() < k || dn < heap.peek()[0]) {
            heap.offer(new float[]{dn, n.item.id});
            if (heap.size() > k) heap.poll();
        }
        int ax = d % dims;
        float diff = q.get(ax) - n.item.emb.get(ax);
        KDNode closer  = diff < 0 ? n.left  : n.right;
        KDNode farther = diff < 0 ? n.right : n.left;
        knn(closer, q, k, d + 1, dist, heap);
        if (heap.size() < k || Math.abs(diff) < heap.peek()[0]) {
            knn(farther, q, k, d + 1, dist, heap);
        }
    }

    public void rebuild(List<VectorItem> items) {
        root = null;
        for (VectorItem v : items) insert(v);
    }
}
