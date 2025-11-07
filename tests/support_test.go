package tests

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"os/exec"
	"testing"
	"time"
)

func TestSupportEndpoint(t *testing.T) {
	if _, ok := os.LookupEnv("OPENAI_API_KEY"); !ok {
		t.Skip("OPENAI_API_KEY not set; skipping integration test")
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	cmd := exec.CommandContext(ctx, "python3", "-m", "app.main")
	cmd.Env = os.Environ()
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Start(); err != nil {
		t.Fatalf("failed to start FastAPI server: %v", err)
	}

	waitCh := make(chan error, 1)
	go func() {
		waitCh <- cmd.Wait()
	}()

	client := &http.Client{Timeout: 2 * time.Second}

	if err := waitForServer(client, waitCh); err != nil {
		t.Fatalf("server failed to become ready: %v", err)
	}

	payload := map[string]string{
		"query": "I need a copy of my receipt.",
	}
	body, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("failed to marshal payload: %v", err)
	}

	resp, err := client.Post("http://127.0.0.1:8000/support", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST /support failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		content, _ := io.ReadAll(resp.Body)
		t.Fatalf("unexpected status %d: %s", resp.StatusCode, string(content))
	}

	var data struct {
		Category  string `json:"category"`
		Sentiment string `json:"sentiment"`
		Response  string `json:"response"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&data); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}

	if data.Category == "" {
		t.Error("expected category to be populated")
	}
	if data.Sentiment == "" {
		t.Error("expected sentiment to be populated")
	}
	if data.Response == "" {
		t.Error("expected response to be populated")
	}

	cancel()

	select {
	case <-time.After(5 * time.Second):
		t.Fatal("server did not shut down in time")
	case err := <-waitCh:
		if err != nil && ctx.Err() == nil {
			t.Fatalf("server exited with error: %v", err)
		}
	}
}

func waitForServer(client *http.Client, waitCh <-chan error) error {
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		select {
		case err := <-waitCh:
			if err != nil {
				return err
			}
			return context.Canceled
		default:
		}

		resp, err := client.Get("http://127.0.0.1:8000/health")
		if err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	return context.DeadlineExceeded
}
