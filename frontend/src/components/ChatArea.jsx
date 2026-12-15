import { useEffect, useRef, useState } from "react";
import { askQuestion } from "../api";

/**
 * Main chat panel where users ask questions about their indexed documents
 * and inspect grounded answers with expandable source citations.
 */
function ChatArea({ k, backendOnline, offlineError }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  // Invisible anchor at the bottom of the message list so we can auto-scroll to new messages
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  async function handleSubmit(event) {
    // Prevent the browser from reloading the whole page when the form submits
    event.preventDefault();

    const trimmed = input.trim();
    if (!trimmed || isLoading || !backendOnline) return;

    // Immediately show the user's message in the chat history
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setIsLoading(true);

    try {
      const result = await askQuestion(trimmed, k);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: result.answer,
          sources: result.sources || [],
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Error: ${err.message}`,
          sources: [],
          isError: true,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }

  function handleClearChat() {
    setMessages([]);
  }

  return (
    <main className="chat-panel">
      <div className="chat-header">
        <div>
          <h2>Ask Alexandria</h2>
          <p className="muted-text">
            Answers are grounded in your indexed documents (English &amp; Greek).
          </p>
        </div>

        {messages.length > 0 && (
          <button
            type="button"
            className="secondary-btn"
            onClick={handleClearChat}
            disabled={isLoading}
          >
            Clear chat
          </button>
        )}
      </div>

      {!backendOnline && offlineError && (
        <p className="error-hint">
          Could not reach FastAPI at <code>http://localhost:8000</code> (
          {offlineError}). Start it with:{" "}
          <code>uvicorn src.api.server:app --reload</code>
        </p>
      )}

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="empty-chat">
            <p>No messages yet.</p>
            <p className="muted-text">
              Upload TXT or PDF files in the sidebar, then ask a question below.
            </p>
          </div>
        ) : (
          messages.map((msg, index) => (
            <div
              key={index}
              className={`message-bubble message-${msg.role} ${
                msg.isError ? "message-error" : ""
              }`}
            >
              <div className="message-role">
                {msg.role === "user" ? "You" : "Alexandria"}
              </div>
              <div className="message-content">{msg.content}</div>

              {msg.sources && msg.sources.length > 0 && (
                <details className="sources-box">
                  <summary>Sources ({msg.sources.length})</summary>
                  <ul>
                    {msg.sources.map((item, srcIdx) => (
                      <li key={`${item.source}-${item.page}-${srcIdx}`}>
                        {item.source} (page {item.page})
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          ))
        )}

        {isLoading && (
          <div className="message-bubble message-assistant loading-bubble">
            <div className="message-role">Alexandria</div>
            <div className="message-content">
              Searching documents and generating answer...
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      <form className="chat-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder="Ask a question about your documents..."
          value={input}
          onChange={(event) => setInput(event.target.value)}
          disabled={!backendOnline || isLoading}
        />
        <button
          type="submit"
          className="primary-btn send-btn"
          disabled={!backendOnline || isLoading || !input.trim()}
        >
          {isLoading ? "Thinking..." : "Send"}
        </button>
      </form>
    </main>
  );
}

export default ChatArea;
