"use strict";

const conversacion = document.getElementById("conversacion");
const formulario = document.getElementById("formulario");
const entrada = document.getElementById("entrada");
const sesion = "web-" + Math.random().toString(36).slice(2, 10);

function agregar(texto, quien, fuentes) {
  const div = document.createElement("div");
  div.className = "mensaje " + quien;
  div.textContent = texto;
  if (fuentes && fuentes.length) {
    const f = document.createElement("span");
    f.className = "fuente";
    f.textContent = "Fuentes: " + fuentes.join(" · ");
    div.appendChild(f);
  }
  conversacion.appendChild(div);
  conversacion.scrollTop = conversacion.scrollHeight;
}

async function enviar(pregunta) {
  agregar(pregunta, "usuario");
  try {
    const r = await fetch("/api/pregunt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pregunta: pregunta, sesion: sesion })
    });
    const datos = await r.json();
    agregar(datos.texto || "Sin respuesta.", "agente", datos.fuentes || []);
  } catch (e) {
    agregar("No pude conectar con el agente. Por favor, escriba por los canales oficiales de " +
            "RedABC: WhatsApp 3138367385.", "agente", []);
  }
}

document.getElementById("foto").addEventListener("change", function (evento) {
  const archivo = evento.target.files && evento.target.files[0];
  if (!archivo) return;
  const lector = new FileReader();
  lector.onload = function () {
    const base64 = String(lector.result).split(",")[1] || "";
    agregar("Envié una foto.", "usuario");
    fetch("/api/foto", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ imagen: base64, pista: document.getElementById("pista").value,
                             sesion: sesion })
    }).then(function (r) { return r.json(); }).then(function (datos) {
      agregar(datos.texto || "Sin respuesta.", "agente", datos.fuentes || []);
    }).catch(function () {
      agregar("No pude procesar la foto. Escribanos por los canales oficiales de RedABC.", "agente", []);
    });
  };
  lector.readAsDataURL(archivo);
});

formulario.addEventListener("submit", function (evento) {
  evento.preventDefault();
  const texto = entrada.value.trim();
  if (!texto) return;
  entrada.value = "";
  enviar(texto);
});

agregar("Agente de mariposas de RedABC. Identifico la familia, el tipo (subfamilia y tribu) y " +
        "la especie registradas en Colombia. Escriba el nombre de una mariposa, suba una foto, o " +
        "digame \"quiero identificar una mariposa\" para la clave de preguntas.", "agente", []);