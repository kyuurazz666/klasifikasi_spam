function predict() {
    let message = document.getElementById("message").value;

    fetch("/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({message: message})
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("result").innerHTML =
            `<b>${data.prediction}</b><br>Probabilitas Spam: ${data.probability}%`;
    });
}
