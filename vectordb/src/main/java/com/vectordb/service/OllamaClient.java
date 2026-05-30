package com.vectordb.service;

import org.springframework.stereotype.Service;

import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

@Service
public class OllamaClient {

    private final String host = "127.0.0.1";
    private final int    port = 11434;

    public String embedModel = "nomic-embed-text";
    public String genModel   = "llama3.2";

    private String esc(String s) {
        StringBuilder sb = new StringBuilder();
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
        return sb.toString();
    }

    public boolean isAvailable() {
        try {
            HttpURLConnection conn = openConn("GET", "/api/tags", 2000, 2000);
            int code = conn.getResponseCode();
            conn.disconnect();
            return code == 200;
        } catch (Exception e) { return false; }
    }

    public List<Float> embed(String text) {
        try {
            String body = "{\"model\":\"" + embedModel + "\",\"prompt\":\"" + esc(text) + "\"}";
            HttpURLConnection conn = openConn("POST", "/api/embeddings", 3000, 30000);
            writeBody(conn, body);
            if (conn.getResponseCode() != 200) return Collections.emptyList();
            String resp = readBody(conn);
            conn.disconnect();
            return parseEmbedding(resp);
        } catch (Exception e) { return Collections.emptyList(); }
    }

    public String generate(String prompt) {
        try {
            String body = "{\"model\":\"" + genModel + "\",\"prompt\":\"" + esc(prompt) + "\",\"stream\":false}";
            HttpURLConnection conn = openConn("POST", "/api/generate", 3000, 180000);
            writeBody(conn, body);
            if (conn.getResponseCode() != 200) return "ERROR: Ollama unavailable. Run: ollama serve";
            String resp = readBody(conn);
            conn.disconnect();
            return extractStr(resp, "response");
        } catch (Exception e) { return "ERROR: Ollama unavailable. Run: ollama serve"; }
    }

    // ── Helpers ──────────────────────────────────────────────────────

    private HttpURLConnection openConn(String method, String path,
                                       int connTimeout, int readTimeout) throws Exception {
        URL url = new URI("http", null, host, port, path, null, null).toURL();
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setRequestMethod(method);
        conn.setConnectTimeout(connTimeout);
        conn.setReadTimeout(readTimeout);
        conn.setRequestProperty("Content-Type", "application/json");
        if ("POST".equals(method)) conn.setDoOutput(true);
        return conn;
    }

    private void writeBody(HttpURLConnection conn, String body) throws Exception {
        try (OutputStream os = conn.getOutputStream()) {
            os.write(body.getBytes(StandardCharsets.UTF_8));
        }
    }

    private String readBody(HttpURLConnection conn) throws Exception {
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
            StringBuilder sb = new StringBuilder();
            String line;
            while ((line = br.readLine()) != null) sb.append(line);
            return sb.toString();
        }
    }

    private List<Float> parseEmbedding(String body) {
        int p = body.indexOf("\"embedding\"");
        if (p < 0) return Collections.emptyList();
        p = body.indexOf('[', p);
        if (p < 0) return Collections.emptyList();
        // find matching ]
        int e = p + 1, depth = 1;
        while (e < body.length() && depth > 0) {
            if      (body.charAt(e) == '[') depth++;
            else if (body.charAt(e) == ']') depth--;
            e++;
        }
        return parseVec(body.substring(p + 1, e - 1));
    }

    public static List<Float> parseVec(String s) {
        List<Float> v = new ArrayList<>();
        for (String t : s.split(",")) {
            t = t.trim();
            if (!t.isEmpty()) {
                try { v.add(Float.parseFloat(t)); } catch (NumberFormatException ignored) {}
            }
        }
        return v;
    }

    private String extractStr(String body, String key) {
        int p = body.indexOf("\"" + key + "\"");
        if (p < 0) return "";
        p = body.indexOf(':', p) + 1;
        while (p < body.length() && Character.isWhitespace(body.charAt(p))) p++;
        if (p >= body.length() || body.charAt(p) != '"') return "";
        p++;
        StringBuilder result = new StringBuilder();
        while (p < body.length()) {
            char c = body.charAt(p);
            if (c == '"') break;
            if (c == '\\' && p + 1 < body.length()) {
                p++;
                result.append(switch (body.charAt(p)) {
                    case '"'  -> '"';
                    case '\\' -> '\\';
                    case 'n'  -> '\n';
                    case 'r'  -> '\r';
                    case 't'  -> '\t';
                    default   -> body.charAt(p);
                });
            } else {
                result.append(c);
            }
            p++;
        }
        return result.toString();
    }
}
