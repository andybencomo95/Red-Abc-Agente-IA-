"use strict";
/* Widget flotante del agente: se inyecta en todas las paginas del espejo de redabc.org.
   Un solo origen con la API (/api/pregunt, /api/foto), texto grande y alto contraste (S2). */
(function () {
  if (document.getElementById("agente-redabc-flotante")) return;

  var API = "http://127.0.0.1:8901";
  var sesion = "web-" + Math.random().toString(36).slice(2, 10);

  var estilo = document.createElement("style");
  estilo.textContent = [
    "#agente-redabc-flotante{position:fixed;right:18px;bottom:18px;z-index:99999;font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}",
    "#agente-boton{width:64px;height:64px;border-radius:50%;border:none;cursor:pointer;background:#2f5d3a;color:#fff;font-size:30px;box-shadow:0 4px 14px rgba(0,0,0,.35)}",
    "#agente-boton:hover{background:#24482b}",
    "#agente-panel{display:none;position:fixed;right:18px;bottom:92px;width:min(420px,94vw);max-height:72vh;background:#fff;border:2px solid #c8d6c8;border-radius:14px;flex-direction:column;overflow:hidden;box-shadow:0 10px 30px rgba(0,0,0,.28)}",
    "#agente-panel.abierto{display:flex}",
    "#agente-cabecera{background:#2f5d3a;color:#fff;padding:12px 14px;font-size:17px;font-weight:700}",
    "#agente-cuerpo{padding:12px;overflow-y:auto;display:flex;flex-direction:column;gap:10px;background:#f7f5ef;min-height:180px}",
    "#agente-cuerpo .m{max-width:92%;padding:10px 12px;border-radius:12px;font-size:17px;line-height:1.5;white-space:pre-wrap}",
    "#agente-cuerpo .u{align-self:flex-end;background:#2f5d3a;color:#fff}",
    "#agente-cuerpo .a{align-self:flex-start;background:#e7f0e7;border:1px solid #c8d6c8}",
    "#agente-cuerpo .src{display:block;margin-top:6px;font-size:12px;color:#4a5a4a}",
    "#agente-pie{padding:10px;border-top:1px solid #c8d6c8;display:flex;flex-direction:column;gap:8px;background:#fff}",
    "#agente-pie textarea{font:inherit;font-size:16px;padding:10px;border:2px solid #c8d6c8;border-radius:10px;resize:vertical}",
    "#agente-pie .fila{display:flex;gap:8px}",
    "#agente-pie button{font:inherit;font-weight:700;font-size:16px;padding:12px 14px;border:none;border-radius:10px;background:#2f5d3a;color:#fff;cursor:pointer}",
    "#agente-pie button.sec{background:#4a5a4a}",
    "#agente-pie input[type=text]{font:inherit;font-size:15px;padding:10px;border:2px solid #c8d6c8;border-radius:10px;flex:1}"
  ].join("\n");
  document.head.appendChild(estilo);

  var raiz = document.createElement("div");
  raiz.id = "agente-redabc-flotante";
  raiz.innerHTML = [
    '<div id="agente-panel" role="dialog" aria-label="Agente de mariposas">',
    '  <div id="agente-cabecera">Agente de Mariposas · RedABC</div>',
    '  <div id="agente-cuerpo" aria-live="educado"></div>',
    '  <div id="agente-pie">',
    '    <div class="fila"><input type="text" id="agente-pista" placeholder="Pista para la foto: planta, región, color (opcional)"></div>',
    '    <div class="fila"><input type="file" id="agente-foto" accept="image/*" style="display:none"><button class="sec" id="agente-boton-foto">Subir foto</button><button id="agente-enviar">Enviar</button></div>',
    '    <textarea id="agente-entrada" rows="2" placeholder="Escriba su pregunta sobre mariposas"></textarea>',
    "  </div>",
    "</div>",
    '<button id="agente-boton" aria-label="Abrir el agente de mariposas">&#129302;</button>'
  ].join("\n");
  document.body.appendChild(raiz);

  var panel = document.getElementById("agente-panel");
  var cuerpo = document.getElementById("agente-cuerpo");
  var entrada = document.getElementById("agente-entrada");
  var pista = document.getElementById("agente-pista");
  var abierto = false;

  document.getElementById("agente-boton").addEventListener("click", function () {
    abierto = !abierto;
    panel.classList.toggle("abierto", abierto);
    if (abierto && cuerpo.childElementCount === 0) saludar();
  });
  document.getElementById("agente-boton-foto").addEventListener("click", function () {
    document.getElementById("agente-foto").click();
  });
  document.getElementById("agente-foto").addEventListener("change", function (evento) {
    var archivo = evento.target.files && evento.target.files[0];
    if (!archivo) return;
    var lector = new FileReader();
    lector.onload = function () {
      agregar("Envié una foto.", "u");
      var base64 = String(lector.result).split(",")[1] || "";
      fetch(API + "/api/foto", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ imagen: base64, pista: pista.value, sesion: sesion })
      }).then(function (r) { return r.json(); }).then(function (d) {
        var pie = (d.fuentes || []);
      if ((d.texto || "").indexOf("(Fuente:") !== -1) pie = [];
      agregar(d.texto || "Sin respuesta.", "a", pie);
      }).catch(function () {
        agregar("No pude conectar con el agente. Verificá que el servidor esté corriendo " +
                "(python -m agente.servidor --port 8901) y recargá la página. También podés " +
                "escribirnos por WhatsApp al 3138367385.", "a");
      });
    };
    lector.readAsDataURL(archivo);
  });
  document.getElementById("agente-enviar").addEventListener("click", enviar);
  entrada.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); enviar(); }
  });

  function agregar(texto, quien, fuentes) {
    var div = document.createElement("div");
    div.className = "m " + quien;
    div.textContent = texto;
    if (fuentes && fuentes.length) {
      var s = document.createElement("span");
      s.className = "src";
      s.textContent = "Fuentes: " + fuentes.join(" · ");
      div.appendChild(s);
    }
    cuerpo.appendChild(div);
    cuerpo.scrollTop = cuerpo.scrollHeight;
  }

  function saludar() {
    agregar("Agente de mariposas de RedABC. Identifico la familia, el tipo (subfamilia y tribu) " +
            "y la especie registradas en Colombia. Escriba el nombre de una mariposa, suba una " +
            "foto, o digame \"quiero identificar una mariposa\" para la clave de preguntas.", "a");
  }

  function enviar() {
    var texto = entrada.value.trim();
    if (!texto) return;
    entrada.value = "";
    agregar(texto, "u");
    fetch(API + "/api/pregunt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pregunta: texto, sesion: sesion })
    }).then(function (r) { return r.json(); }).then(function (d) {
      var pie = (d.fuentes || []);
      if ((d.texto || "").indexOf("(Fuente:") !== -1) pie = [];
      agregar(d.texto || "Sin respuesta.", "a", pie);
    }).catch(function () {
      agregar("No pude conectar con el agente. Verificá que el servidor esté corriendo " +
              "(python -m agente.servidor --port 8901) y recargá la página. También podés " +
              "escribirnos por WhatsApp al 3138367385.", "a");
    });
  }
})();