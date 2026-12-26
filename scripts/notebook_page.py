"""Shows the chatbot page inside a notebook.

The Data Lab doesn't forward web pages, so http://localhost:8000 can't be opened
from outside. Here the notebook passes the questions on to the chatbot.
"""
import base64

import anywidget
import requests
import traitlets

SERVER = "http://localhost:8000"

# goes into the page: hands every request to the notebook instead of the network
FETCH = """<script>
const waiting = {};
let last = 0;
window.fetch = (url, {method = "GET", body = null} = {}) => new Promise(done => {
  waiting[++last] = done;
  parent.postMessage({id: last, url, method, body}, "*");
});
addEventListener("message", ({data}) => {
  waiting[data.id]?.(new Response(data.body, {status: data.status}));
  delete waiting[data.id];
});
</script>"""


class Page(anywidget.AnyWidget):
    _esm = """
    function render({model, el}) {
      const frame = document.createElement("iframe");
      frame.srcdoc = model.get("html");
      frame.style = "width: 100%; height: 85vh; border: 0";
      const ask = event => { if (event.source === frame.contentWindow) model.send(event.data); };
      const answer = message => frame.contentWindow.postMessage(message, "*");
      window.addEventListener("message", ask);
      model.on("msg:custom", answer);
      el.append(frame);
      return () => { window.removeEventListener("message", ask); model.off("msg:custom", answer); };
    }
    export default {render};
    """
    html = traitlets.Unicode().tag(sync=True)

    def __init__(self):
        html = requests.get(SERVER, timeout=30)
        html.encoding = "utf-8"
        picture = requests.get(f"{SERVER}/hintergrund", timeout=30)
        address = f"data:{picture.headers['content-type']};base64,{base64.b64encode(picture.content).decode()}"
        super().__init__(html=html.text.replace("<head>", f"<head>{FETCH}").replace("url(hintergrund)", f"url({address})"))
        self.on_msg(self.pass_on)

    def pass_on(self, _, message, buffers):
        if message["url"] not in ("compare", "documents"):
            return
        try:
            response = requests.request(message["method"], f"{SERVER}/{message['url']}", timeout=900,
                                        data=(message["body"] or "").encode(), headers={"Content-Type": "application/json"})
            self.send({"id": message["id"], "status": response.status_code, "body": response.text})
        except requests.RequestException as error:
            self.send({"id": message["id"], "status": 503, "body": f'{{"detail": "{type(error).__name__}"}}'})
