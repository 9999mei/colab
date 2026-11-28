/* Colab GPU Manager — shared management-API client (classic script, one namespace: window.ColabApi).
 * Every page script calls the manager through apiFetch so HTTP and error handling live in one place.
 * Errors carry the contract's ErrorDetail: err.status (HTTP), err.code (ErrorCode), err.details.
 */
(() => {
  "use strict";

  /** Reads a management-API answer (status + body text): JSON payload, or an Error carrying err.status / err.code / err.details. */
  function readPayload(status, ok, text) {
    if (status === 204) return null;
    let payload = null;
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch (_err) {
        if (!ok) {
          const e = new Error(`HTTP ${status}: ${text.slice(0, 160)}`);
          e.status = status;
          throw e;
        }
        throw new Error(`返回内容不是合法 JSON（HTTP ${status}）`);
      }
    }
    if (!ok) {
      const detail = payload && payload.error;
      const msg = (detail && detail.message) || `请求失败（HTTP ${status}）`;
      const err = new Error(msg);
      err.status = status;
      err.code = detail ? detail.code : null;
      err.details = detail ? detail.details : null;
      throw err;
    }
    return payload;
  }

  async function readResponse(resp) {
    return readPayload(resp.status, resp.ok, resp.status === 204 ? "" : await resp.text());
  }

  async function apiFetch(method, path, body) {
    const opts = { method, headers: {} };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    return readResponse(await fetch(path, opts));
  }

  /**
   * Multipart upload of one file under `field` (the 生成 upload route streams it to the instance). onProgress(pct)
   * reports the bytes sent (0–100); XMLHttpRequest, because fetch cannot report upload progress.
   */
  function apiUpload(path, field, file, onProgress) {
    const form = new FormData();
    form.append(field, file, file.name);
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", path);
      if (onProgress) {
        xhr.upload.addEventListener("progress", (ev) => {
          if (ev.lengthComputable) onProgress(Math.min(100, Math.round((ev.loaded / ev.total) * 100)));
        });
      }
      xhr.addEventListener("load", () => {
        try {
          resolve(readPayload(xhr.status, xhr.status >= 200 && xhr.status < 300, xhr.responseText));
        } catch (err) {
          reject(err);
        }
      });
      xhr.addEventListener("error", () => reject(new Error(`上传失败：连不上管理器（${file.name}）`)));
      xhr.addEventListener("abort", () => reject(new Error(`上传已中断（${file.name}）`)));
      xhr.send(form);
    });
  }

  window.ColabApi = Object.freeze({ apiFetch, apiUpload });
})();
