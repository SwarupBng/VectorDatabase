package com.vectordb.controller;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.vectordb.distance.DistanceFunctions;
import com.vectordb.model.DocItem;
import com.vectordb.model.VectorItem;
import com.vectordb.service.*;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.*;
import org.springframework.web.bind.annotation.*;

import java.util.*;
import java.util.stream.Collectors;

@RestController
@CrossOrigin(origins = "*", methods = {RequestMethod.GET, RequestMethod.POST,
        RequestMethod.DELETE, RequestMethod.OPTIONS})
public class VectorController {

    @Autowired private VectorDBService   db;
    @Autowired private DocumentDBService docDB;
    @Autowired private OllamaClient      ollama;

    private final ObjectMapper mapper = new ObjectMapper();

    // ── /search ─────────────────────────────────────────────────────

    @GetMapping("/search")
    public ResponseEntity<String> search(
            @RequestParam("v") String vParam,
            @RequestParam(defaultValue = "5") int k,
            @RequestParam(defaultValue = "cosine") String metric,
            @RequestParam(defaultValue = "hnsw") String algo) {

        List<Float> q = OllamaClient.parseVec(vParam);
        if (q.size() != VectorDBService.DIMS)
            return err("need " + VectorDBService.DIMS + "D vector");

        var out = db.search(q, k, metric, algo);
        StringBuilder sb = new StringBuilder();
        sb.append("{\"results\":[");
        for (int i = 0; i < out.hits.size(); i++) {
            if (i > 0) sb.append(',');
            var h = out.hits.get(i);
            sb.append("{\"id\":").append(h.id)
              .append(",\"metadata\":").append(jS(h.meta))
              .append(",\"category\":").append(jS(h.cat))
              .append(",\"distance\":").append(String.format("%.6f", h.dist))
              .append(",\"embedding\":").append(jVec(h.emb)).append('}');
        }
        sb.append("],\"latencyUs\":").append(out.us)
          .append(",\"algo\":").append(jS(out.algo))
          .append(",\"metric\":").append(jS(out.metric)).append('}');
        return json(sb.toString());
    }

    // ── /insert ─────────────────────────────────────────────────────

    @PostMapping("/insert")
    public ResponseEntity<String> insert(@RequestBody String body) {
        try {
            JsonNode n = mapper.readTree(body);
            String meta = n.path("metadata").asText();
            String cat  = n.path("category").asText();
            List<Float> emb = new ArrayList<>();
            n.path("embedding").forEach(e -> emb.add((float) e.asDouble()));
            if (meta.isEmpty() || emb.size() != VectorDBService.DIMS)
                return err("invalid body");
            int id = db.insert(meta, cat, emb, DistanceFunctions::cosine);
            return json("{\"id\":" + id + "}");
        } catch (Exception e) { return err("invalid body"); }
    }

    // ── /delete/{id} ─────────────────────────────────────────────────

    @DeleteMapping("/delete/{id}")
    public ResponseEntity<String> delete(@PathVariable int id) {
        boolean ok = db.remove(id);
        return json("{\"ok\":" + ok + "}");
    }

    // ── /items ───────────────────────────────────────────────────────

    @GetMapping("/items")
    public ResponseEntity<String> items() {
        var items = db.all();
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < items.size(); i++) {
            if (i > 0) sb.append(',');
            VectorItem v = items.get(i);
            sb.append("{\"id\":").append(v.id)
              .append(",\"metadata\":").append(jS(v.metadata))
              .append(",\"category\":").append(jS(v.category))
              .append(",\"embedding\":").append(jVec(v.emb)).append('}');
        }
        sb.append(']');
        return json(sb.toString());
    }

    // ── /benchmark ───────────────────────────────────────────────────

    @GetMapping("/benchmark")
    public ResponseEntity<String> benchmark(
            @RequestParam("v") String vParam,
            @RequestParam(defaultValue = "5") int k,
            @RequestParam(defaultValue = "cosine") String metric) {

        List<Float> q = OllamaClient.parseVec(vParam);
        if (q.size() != VectorDBService.DIMS)
            return err("need " + VectorDBService.DIMS + "D vector");

        var b = db.benchmark(q, k, metric);
        return json("{\"bruteforceUs\":" + b.bfUs
                + ",\"kdtreeUs\":"       + b.kdUs
                + ",\"hnswUs\":"         + b.hnswUs
                + ",\"itemCount\":"      + b.n + "}");
    }

    // ── /hnsw-info ───────────────────────────────────────────────────

    @GetMapping("/hnsw-info")
    public ResponseEntity<String> hnswInfo() {
        var gi = db.hnswInfo();
        StringBuilder sb = new StringBuilder();
        sb.append("{\"topLayer\":").append(gi.topLayer)
          .append(",\"nodeCount\":").append(gi.nodeCount)
          .append(",\"nodesPerLayer\":[").append(listInts(gi.nodesPerLayer)).append("]")
          .append(",\"edgesPerLayer\":[").append(listInts(gi.edgesPerLayer)).append("]")
          .append(",\"nodes\":[");
        for (int i = 0; i < gi.nodes.size(); i++) {
            if (i > 0) sb.append(',');
            var nd = gi.nodes.get(i);
            sb.append("{\"id\":").append(nd.id)
              .append(",\"metadata\":").append(jS(nd.metadata))
              .append(",\"category\":").append(jS(nd.category))
              .append(",\"maxLyr\":").append(nd.maxLyr).append('}');
        }
        sb.append("],\"edges\":[");
        for (int i = 0; i < gi.edges.size(); i++) {
            if (i > 0) sb.append(',');
            var e = gi.edges.get(i);
            sb.append("{\"src\":").append(e.src)
              .append(",\"dst\":").append(e.dst)
              .append(",\"lyr\":").append(e.lyr).append('}');
        }
        sb.append("]}");
        return json(sb.toString());
    }

    // ── /status ──────────────────────────────────────────────────────

    @GetMapping("/status")
    public ResponseEntity<String> status() {
        boolean up = ollama.isAvailable();
        return json("{\"ollamaAvailable\":" + up
                + ",\"embedModel\":"        + jS(ollama.embedModel)
                + ",\"genModel\":"          + jS(ollama.genModel)
                + ",\"docCount\":"          + docDB.size()
                + ",\"docDims\":"           + docDB.getDims()
                + ",\"demoDims\":"          + VectorDBService.DIMS
                + ",\"demoCount\":"         + db.size() + "}");
    }

    // ── /stats ───────────────────────────────────────────────────────

    @GetMapping("/stats")
    public ResponseEntity<String> stats() {
        return json("{\"count\":"      + db.size()
                + ",\"dims\":"         + VectorDBService.DIMS
                + ",\"algorithms\":[\"bruteforce\",\"kdtree\",\"hnsw\"]"
                + ",\"metrics\":[\"euclidean\",\"cosine\",\"manhattan\"]}");
    }

    // ── /doc/insert ──────────────────────────────────────────────────

    @PostMapping("/doc/insert")
    public ResponseEntity<String> docInsert(@RequestBody String body) {
        try {
            JsonNode n = mapper.readTree(body);
            String title = n.path("title").asText();
            String text  = n.path("text").asText();
            if (title.isEmpty() || text.isEmpty()) return err("need title and text");

            var chunks = TextChunker.chunk(text, 250, 30);
            List<Integer> ids = new ArrayList<>();

            for (int i = 0; i < chunks.size(); i++) {
                List<Float> emb = ollama.embed(chunks.get(i));
                if (emb.isEmpty())
                    return err("Ollama unavailable. Install from https://ollama.com then run: " +
                               "ollama pull nomic-embed-text && ollama pull llama3.2");
                String chunkTitle = (chunks.size() > 1)
                        ? title + " [" + (i + 1) + "/" + chunks.size() + "]" : title;
                ids.add(docDB.insert(chunkTitle, chunks.get(i), emb));
            }

            StringBuilder sb = new StringBuilder("{\"ids\":[");
            for (int i = 0; i < ids.size(); i++) { if (i > 0) sb.append(','); sb.append(ids.get(i)); }
            sb.append("],\"chunks\":").append(chunks.size())
              .append(",\"dims\":").append(docDB.getDims()).append('}');
            return json(sb.toString());
        } catch (Exception e) { return err("invalid body"); }
    }

    // ── /doc/delete/{id} ─────────────────────────────────────────────

    @DeleteMapping("/doc/delete/{id}")
    public ResponseEntity<String> docDelete(@PathVariable int id) {
        boolean ok = docDB.remove(id);
        return json("{\"ok\":" + ok + "}");
    }

    // ── /doc/list ────────────────────────────────────────────────────

    @GetMapping("/doc/list")
    public ResponseEntity<String> docList() {
        var docs = docDB.all();
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < docs.size(); i++) {
            if (i > 0) sb.append(',');
            DocItem d = docs.get(i);
            String preview = d.text.length() > 120 ? d.text.substring(0, 120) + "…" : d.text;
            int words = d.text.split("\\s+").length;
            sb.append("{\"id\":").append(d.id)
              .append(",\"title\":").append(jS(d.title))
              .append(",\"preview\":").append(jS(preview))
              .append(",\"words\":").append(words).append('}');
        }
        sb.append(']');
        return json(sb.toString());
    }

    // ── /doc/search ──────────────────────────────────────────────────

    @PostMapping("/doc/search")
    public ResponseEntity<String> docSearch(@RequestBody String body) {
        try {
            JsonNode n = mapper.readTree(body);
            String question = n.path("question").asText();
            int k = n.path("k").asInt(3);
            if (question.isEmpty()) return err("need question");

            List<Float> qEmb = ollama.embed(question);
            if (qEmb.isEmpty()) return err("Ollama unavailable");

            var hits = docDB.search(qEmb, k, 0.7f);
            StringBuilder sb = new StringBuilder("{\"contexts\":[");
            for (int i = 0; i < hits.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"id\":").append(hits.get(i).getValue().id)
                  .append(",\"title\":").append(jS(hits.get(i).getValue().title))
                  .append(",\"distance\":").append(String.format("%.4f", hits.get(i).getKey())).append('}');
            }
            sb.append("]}");
            return json(sb.toString());
        } catch (Exception e) { return err("invalid body"); }
    }

    // ── /doc/ask ─────────────────────────────────────────────────────

    @PostMapping("/doc/ask")
    public ResponseEntity<String> docAsk(@RequestBody String body) {
        try {
            JsonNode n = mapper.readTree(body);
            String question = n.path("question").asText();
            int k = n.path("k").asInt(3);
            if (question.isEmpty()) return err("need question");

            // Step 1: embed
            List<Float> qEmb = ollama.embed(question);
            if (qEmb.isEmpty()) return err("Ollama unavailable");

            // Step 2: retrieve
            var hits = docDB.search(qEmb, k, 0.7f);

            // Step 3: build prompt
            StringBuilder ctx = new StringBuilder();
            for (int i = 0; i < hits.size(); i++) {
                ctx.append("[").append(i + 1).append("] ").append(hits.get(i).getValue().title)
                   .append(":\n").append(hits.get(i).getValue().text).append("\n\n");
            }
            String prompt =
                "You are a helpful assistant. Answer the user's question directly. " +
                "Use the provided context if it contains relevant information. " +
                "If it doesn't, just use your own general knowledge. " +
                "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like " +
                "'the context doesn't mention'. Just answer the question naturally.\n\n" +
                "Context:\n" + ctx +
                "Question: " + question + "\n\nAnswer:";

            // Step 4: generate
            String answer = ollama.generate(prompt);

            // Step 5: respond
            StringBuilder sb = new StringBuilder();
            sb.append("{\"answer\":").append(jS(answer))
              .append(",\"model\":").append(jS(ollama.genModel))
              .append(",\"contexts\":[");
            for (int i = 0; i < hits.size(); i++) {
                if (i > 0) sb.append(',');
                DocItem di = hits.get(i).getValue();
                sb.append("{\"id\":").append(di.id)
                  .append(",\"title\":").append(jS(di.title))
                  .append(",\"text\":").append(jS(di.text))
                  .append(",\"distance\":").append(String.format("%.4f", hits.get(i).getKey())).append('}');
            }
            sb.append("],\"docCount\":").append(docDB.size()).append('}');
            return json(sb.toString());
        } catch (Exception e) { return err("error: " + e.getMessage()); }
    }

    // ── Helpers ──────────────────────────────────────────────────────

    private ResponseEntity<String> json(String body) {
        return ResponseEntity.ok()
                .contentType(MediaType.APPLICATION_JSON)
                .body(body);
    }

    private ResponseEntity<String> err(String msg) {
        return ResponseEntity.badRequest()
                .contentType(MediaType.APPLICATION_JSON)
                .body("{\"error\":\"" + msg + "\"}");
    }

    /** JSON-escape a string and wrap in double-quotes. */
    private String jS(String s) {
        if (s == null) return "\"\"";
        StringBuilder sb = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"'  -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default   -> sb.append(c);
            }
        }
        return sb.append('"').toString();
    }

    private String jVec(List<Float> v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(String.format("%.4f", v.get(i)));
        }
        return sb.append(']').toString();
    }

    private String listInts(List<Integer> ints) {
        return ints.stream().map(String::valueOf).collect(Collectors.joining(","));
    }
}
