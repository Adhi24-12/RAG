/* ==========================================================================
   UIAI GYM - FRONTEND INTERACTION & CHATBOT INTEGRATION SCRIPT
   ========================================================================== */

// Backend API Configuration
const API_BASE_URL = 'http://localhost:8000';

// Global Chat State
let chatHistory = [];
let isWaitingForResponse = false;

// DOM Element References
const chatModal = document.getElementById('chatModal');
const chatBody = document.getElementById('chatBody');
const chatInput = document.getElementById('chatInput');
const chatForm = document.getElementById('chatForm');
const typingIndicator = document.getElementById('typingIndicator');
const chatSuggestions = document.getElementById('chatSuggestions');

/* ==========================================================================
   CHATBOT MODAL TOGGLE & NAVIGATION
   ========================================================================== */

function toggleChat() {
  if (!chatModal) return;
  chatModal.classList.toggle('active');
  if (chatModal.classList.contains('active')) {
    setTimeout(() => {
      chatInput.focus();
      scrollToBottom();
    }, 100);
  }
}

function openChatWithQuery(query) {
  if (!chatModal.classList.contains('active')) {
    chatModal.classList.add('active');
  }
  setTimeout(() => {
    chatInput.value = query;
    autoResizeTextarea(chatInput);
    handleChatSubmit(new Event('submit'));
  }, 150);
}

function sendSuggestedQuery(queryText) {
  chatInput.value = queryText;
  autoResizeTextarea(chatInput);
  handleChatSubmit(new Event('submit'));
}

function scrollToBottom() {
  if (chatBody) {
    chatBody.scrollTop = chatBody.scrollHeight;
  }
}

function autoResizeTextarea(textarea) {
  textarea.style.height = 'auto';
  textarea.style.height = Math.min(textarea.scrollHeight, 120) + 'px';
}

function handleKeyDown(event) {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
}

function clearChatHistory() {
  chatHistory = [];
  chatBody.innerHTML = `
    <div class="chat-message bot-message">
      <div class="message-avatar">✦</div>
      <div class="message-content">
        <p>Hi! I'm <strong>UIAI AI</strong>, your personal gym assistant.</p>
        <p>Ask me about memberships, pricing, class schedules, trainers, equipment, or facility rules!</p>
      </div>
    </div>
    <div class="chat-suggestions" id="chatSuggestions">
      <p class="suggestions-label">Suggested Questions:</p>
      <button class="suggestion-pill" onclick="sendSuggestedQuery('What are your membership plans?')">What are your membership plans?</button>
      <button class="suggestion-pill" onclick="sendSuggestedQuery('What are the gym timings?')">What are the gym timings?</button>
      <button class="suggestion-pill" onclick="sendSuggestedQuery('What classes do you offer?')">What classes do you offer?</button>
      <button class="suggestion-pill" onclick="sendSuggestedQuery('Who are your personal trainers?')">Who are your trainers?</button>
      <button class="suggestion-pill" onclick="sendSuggestedQuery('What equipment do you have?')">What equipment do you have?</button>
    </div>
  `;
  scrollToBottom();
}


/* ==========================================================================
   MESSAGE RENDERING & API INTEGRATION
   ========================================================================== */

function appendUserMessage(text) {
  // Hide initial suggestions once user starts asking
  const suggestions = document.getElementById('chatSuggestions');
  if (suggestions) suggestions.style.display = 'none';

  const userDiv = document.createElement('div');
  userDiv.className = 'chat-message user-message';
  userDiv.innerHTML = `
    <div class="message-avatar"><i class="fa-solid fa-user"></i></div>
    <div class="message-content">
      <p>${escapeHtml(text)}</p>
    </div>
  `;
  chatBody.appendChild(userDiv);
  scrollToBottom();
}

function appendBotMessage(answer, sources = []) {
  const botDiv = document.createElement('div');
  botDiv.className = 'chat-message bot-message';

  let formattedAnswer = formatMarkdownText(answer);

  let sourcesHtml = '';
  if (sources && sources.length > 0) {
    const sourcePills = sources.map(s => `
      <span class="source-pill" title="Similarity Score: ${(s.score * 100).toFixed(1)}%">
        📄 ${escapeHtml(s.display_name || s.source)}
      </span>
    `).join('');
    
    sourcesHtml = `
      <div class="sources-tag">
        <strong>Sources:</strong><br/>
        ${sourcePills}
      </div>
    `;
  }

  botDiv.innerHTML = `
    <div class="message-avatar">✦</div>
    <div class="message-content">
      <div>${formattedAnswer}</div>
      ${sourcesHtml}
    </div>
  `;

  chatBody.appendChild(botDiv);
  scrollToBottom();
}

function showTypingIndicator() {
  if (typingIndicator) {
    typingIndicator.style.display = 'flex';
    scrollToBottom();
  }
}

function hideTypingIndicator() {
  if (typingIndicator) {
    typingIndicator.style.display = 'none';
  }
}

/* ==========================================================================
   SUBMIT HANDLER & API CALL
   ========================================================================== */

async function handleChatSubmit(event) {
  event.preventDefault();
  if (isWaitingForResponse) return;

  const query = chatInput.value.trim();
  if (!query) return;

  // Clear input
  chatInput.value = '';
  chatInput.style.height = 'auto';

  // Render user message
  appendUserMessage(query);

  // Set loading state
  isWaitingForResponse = true;
  showTypingIndicator();

  // Prepare payload with short history
  const payload = {
    message: query,
    chat_history: chatHistory.slice(-6)
  };

  try {
    const response = await fetch(`${API_BASE_URL}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    hideTypingIndicator();

    if (!response.ok) {
      throw new Error(`Server status ${response.status}`);
    }

    const data = await response.json();
    const answer = data.answer || "I couldn't process your request right now.";
    const sources = data.sources || [];

    // Append to UI
    appendBotMessage(answer, sources);

    // Update internal chat history buffer
    chatHistory.push({ role: 'user', content: query });
    chatHistory.push({ role: 'assistant', content: answer });

  } catch (error) {
    console.error('Chat error:', error);
    hideTypingIndicator();
    appendBotMessage(
      "Sorry, I'm having trouble connecting right now. Please ensure the UIAI Gym backend server is running.",
      []
    );
  } finally {
    isWaitingForResponse = false;
  }
}


/* ==========================================================================
   HELPER UTILITIES
   ========================================================================== */

function escapeHtml(text) {
  const div = document.createElement('div');
  div.innerText = text;
  return div.innerHTML;
}

function formatMarkdownText(text) {
  let formatted = escapeHtml(text);
  // Bold text: **text**
  formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  // Newlines to <br>
  formatted = formatted.replace(/\n/g, '<br/>');
  return formatted;
}

/* ==========================================================================
   FAQ ACCORDION & PAGE LOGIC
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
  const faqItems = document.querySelectorAll('.faq-item');
  faqItems.forEach(item => {
    item.addEventListener('click', () => {
      faqItems.forEach(other => {
        if (other !== item) other.classList.remove('active');
      });
      item.classList.toggle('active');
    });
  });
});
