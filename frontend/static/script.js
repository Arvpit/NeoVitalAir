const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");

if (fileInput) {
    fileInput.addEventListener("change", () => {
        preview.innerHTML = "";
        const img = document.createElement("img");
        img.src = URL.createObjectURL(fileInput.files[0]);
        img.className = "img-fluid rounded";
        preview.appendChild(img);
    });
}
