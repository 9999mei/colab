/* Colab GPU Manager — shared management-API client (classic script, one namespace: window.ColabApi).
 * Every page script calls the manager through apiFetch so HTTP and error handling live in one place.
 * Errors carry the contract's ErrorDetail: err.status (HTTP), err.code (ErrorCode), err.details.
 */
(() => {
  "use strict";

  /** Reads a management-API response: JSON payload, or an Error carrying err.status / err.code / err.details. */
  async function readResponse(resp) {
    if (resp.status === 204) return null;
    const text = await resp.text();
    let payload = null;
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch (_err) {
        if (!resp.ok) {
          const e = new Error(`HTTP ${resp.status}: ${text.slice(0, 160)}`);
          e.status = resp.status;
          throw e;
        }
        throw new Error(`返回内容不是合法 JSON（HTTP ${resp.status}）`);
      }
    }
    if (!resp.ok) {
      const detail = payload && payload.error;
      const msg = (detail && detail.message) || `请求失败（HTTP ${resp.status}）`;
      const err = new Error(msg);
      err.status = resp.status;
      err.code = detail ? detail.code : null;
      err.details = detail ? detail.details : null;
      throw err;
    }
    return payload;
  }

  async function apiFetch(method, path, body) {
    const opts = { method, headers: {} };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    return readResponse(await fetch(path, opts));
  }

  /** Multipart upload of one file under `field` (the 生成 upload route streams it to the instance). */
  async function apiUpload(path, field, file) {
    const form = new FormData();
    form.append(field, file, file.name);
    return readResponse(await fetch(path, { method: "POST", body: form }));
  }

  window.ColabApi = Object.freeze({ apiFetch, apiUpload });
})();
