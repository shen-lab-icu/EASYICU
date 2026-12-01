customElements.define('pi-engine-review', class extends HTMLElement {
  async connectedCallback() {
    const url = '/api/copilot/pi/engine-runs/' + encodeURIComponent(this.dataset.run)
      + '/review?project_id=' + encodeURIComponent(this.dataset.project);
    this.innerHTML = '<pre></pre><form hidden><label>Population or export changes (JSON)<textarea></textarea></label> <button value="edit">Review changes</button> <button value="confirm">Confirm</button> <button value="cancel">Cancel</button></form><p role="status"></p>';
    const form = this.querySelector('form'), status = this.querySelector('p');
    const request = async options => (await fetch(url, { ...options, cache: 'no-store', credentials: 'same-origin' })).json();
    let card = await request().catch(() => ({}));
    const show = () => {
      this.querySelector('pre').textContent = JSON.stringify(card, (key, value) => key === 'digest' ? undefined : value, 2);
      form.hidden = !card.digest;
    };
    form.onsubmit = async event => {
      event.preventDefault();
      try {
        const action = event.submitter.value, body = { action, digest: card.digest };
        if (action === 'edit') body.changes = JSON.parse(form.querySelector('textarea').value);
        const result = await request({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        status.textContent = result.error_code || '';
        if (result.error_code) { card = await request(); show(); }
        else window.EasyICU.guidedPi.optional('piEngine')?.load(this.dataset.project);
      } catch (_) { status.textContent = 'The review could not be submitted.'; }
    };
    show();
  }
});
