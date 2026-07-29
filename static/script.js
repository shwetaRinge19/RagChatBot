async function sendQuestion() {
    const questionInput = document.getElementById("user-input");
    const question = questionInput.value.trim();

    if (question === "") {
        alert("Please enter a question.");
        return;
    }

    const chat = document.getElementById("messages");
    chat.innerHTML += `<div class="message user">${question}</div>`;
    questionInput.value = "";
    chat.scrollTop = chat.scrollHeight;

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ question: question })
        });

        if (!response.ok) {
            throw new Error(`Server responded with ${response.status}`);
        }

        const data = await response.json();
        chat.innerHTML += `<div class="message bot">${data.answer}</div>`;
        chat.scrollTop = chat.scrollHeight;
    } catch (err) {
        chat.innerHTML += `<div class="message bot">Error: could not get a response.</div>`;
        console.error("Fetch failed:", err);
    }
}
