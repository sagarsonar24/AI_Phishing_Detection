const button = document.querySelector("#scan");
button.addEventListener("click", async () => {
  const url = document.querySelector("#url").value.trim();
  const status = document.querySelector("#status");
  const result = document.querySelector("#result");
  result.hidden = true;
  if (!url) { status.textContent = "Enter a URL first."; return; }
  button.disabled = true;
  status.textContent = "Analyzing URL… first model use may download model files.";
  try {
    const response = await fetch("/api/scan", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({url})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Request failed");
    result.textContent = JSON.stringify(data, null, 2);
    result.hidden = false;
    status.textContent = "Analysis response received.";
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    button.disabled = false;
  }
});
