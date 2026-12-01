customElements.define('pi-engine-review', class extends HTMLElement {
  async connectedCallback() {
    const url = '/api/copilot/pi/engine-runs/' + encodeURIComponent(this.dataset.run)
      + '/review?project_id=' + encodeURIComponent(this.dataset.project);
    this.innerHTML = '<pre></pre><form hidden><label>Population or export changes (JSON)<textarea></textarea></label><select aria-label="Design amendment" hidden></select> <button value="edit">Review changes</button> <button value="confirm">Confirm</button> <button value="cancel">Cancel</button></form><p role="status"></p>';
    const form = this.querySelector('form'), status = this.querySelector('p');
    const amendments = form.querySelector('select');
    const request = async options => (await fetch(url, { ...options, cache: 'no-store', credentials: 'same-origin' })).json();
    let card = await request().catch(() => ({}));
    const show = () => {
      this.querySelector('pre').textContent = JSON.stringify(card, (key, value) => key === 'digest' ? undefined : value, 2);
      form.hidden = !card.digest;
      const finding = card.kind === 'finding';
      const options = finding && Array.isArray(card.options) ? card.options.filter(row => row.option_id !== 'stop_and_review') : [];
      amendments.replaceChildren(...options.map(row => new Option(row.label, row.option_id)));
      amendments.hidden = !options.length;
      form.querySelector('label').hidden = finding;
      form.querySelector('[value=confirm]').hidden = finding;
      form.querySelector('[value=edit]').hidden = finding && !options.length;
      form.querySelector('[value=cancel]').textContent = finding ? 'Stop and review' : 'Cancel';
    };
    form.onsubmit = async event => {
      event.preventDefault();
      try {
        const action = event.submitter.value, body = { action, digest: card.digest };
        if (action === 'edit') body.changes = card.kind === 'finding'
          ? { option_id: amendments.value } : JSON.parse(form.querySelector('textarea').value);
        const result = await request({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        status.textContent = result.error_code || '';
        if (result.error_code) { card = await request(); show(); }
        else window.EasyICU.guidedPi.optional('piEngine')?.load(this.dataset.project);
      } catch (_) { status.textContent = 'The review could not be submitted.'; }
    };
    show();
  }
});
