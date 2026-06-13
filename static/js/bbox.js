// bbox.js — Manual bounding box drawing on canvas overlay

(function () {
    const canvas  = document.getElementById('bbox-canvas');
    const ctx     = canvas.getContext('2d');
    const img     = document.getElementById('result-image');
    const listEl  = document.getElementById('bbox-list');
    const inputEl = document.getElementById('manual_boxes');

    let drawing  = false;
    let startX   = 0;
    let startY   = 0;
    let boxes    = [];          // { x1, y1, x2, y2, label }
    let activeBox = null;       // box being drawn right now

    // Keep canvas pixel dimensions in sync with the rendered image size
    function syncSize() {
        const w = img.getBoundingClientRect().width;
        const h = img.getBoundingClientRect().height;
        if (w === 0 || h === 0) return;   // not laid out yet
        canvas.width  = w;
        canvas.height = h;
        canvas.style.width  = w + 'px';
        canvas.style.height = h + 'px';
        redraw();
    }

    // Wait for full page layout before syncing
    if (img.complete && img.naturalWidth > 0) {
        // Already cached — defer one frame so layout is done
        requestAnimationFrame(syncSize);
    } else {
        img.addEventListener('load', function () {
            requestAnimationFrame(syncSize);
        });
    }
    window.addEventListener('resize', syncSize);

    // ── Drawing events ──────────────────────────────────────────

    canvas.addEventListener('mousedown', function (e) {
        const r = canvas.getBoundingClientRect();
        startX  = e.clientX - r.left;
        startY  = e.clientY - r.top;
        drawing = true;
        activeBox = { x1: startX, y1: startY, x2: startX, y2: startY, label: '' };
    });

    canvas.addEventListener('mousemove', function (e) {
        if (!drawing) return;
        const r = canvas.getBoundingClientRect();
        activeBox.x2 = e.clientX - r.left;
        activeBox.y2 = e.clientY - r.top;
        redraw();
    });

    canvas.addEventListener('mouseup', function (e) {
        if (!drawing) return;
        drawing = false;

        const w = Math.abs(activeBox.x2 - activeBox.x1);
        const h = Math.abs(activeBox.y2 - activeBox.y1);

        // Ignore tiny accidental clicks
        if (w < 8 || h < 8) { activeBox = null; redraw(); return; }

        const label = prompt('Enter label for this bounding box:');
        if (!label || !label.trim()) { activeBox = null; redraw(); return; }

        activeBox.label = label.trim();

        // Normalise so x1 < x2, y1 < y2
        const box = {
            x1:     Math.round(Math.min(activeBox.x1, activeBox.x2)),
            y1:     Math.round(Math.min(activeBox.y1, activeBox.y2)),
            x2:     Math.round(Math.max(activeBox.x1, activeBox.x2)),
            y2:     Math.round(Math.max(activeBox.y1, activeBox.y2)),
            label:  activeBox.label
        };
        box.x      = box.x1;
        box.y      = box.y1;
        box.width  = box.x2 - box.x1;
        box.height = box.y2 - box.y1;

        boxes.push(box);
        activeBox = null;
        updateUI();
    });

    // ── Rendering ───────────────────────────────────────────────

    function redraw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        boxes.forEach(function (b, i) {
            drawBox(b.x1, b.y1, b.x2, b.y2, b.label, i);
        });

        if (activeBox && drawing) {
            ctx.strokeStyle = '#e74c3c';
            ctx.lineWidth   = 2;
            ctx.setLineDash([5, 3]);
            ctx.strokeRect(
                activeBox.x1, activeBox.y1,
                activeBox.x2 - activeBox.x1,
                activeBox.y2 - activeBox.y1
            );
            ctx.setLineDash([]);
        }
    }

    function drawBox(x1, y1, x2, y2, label, idx) {
        ctx.strokeStyle = '#e67e22';
        ctx.lineWidth   = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        // Label tag
        ctx.fillStyle = '#e67e22';
        const text  = (idx + 1) + '. ' + label;
        const tw    = ctx.measureText(text).width + 8;
        ctx.fillRect(x1, y1 - 20, tw, 20);
        ctx.fillStyle = '#fff';
        ctx.font      = '12px Arial';
        ctx.fillText(text, x1 + 4, y1 - 5);
    }

    // ── UI list + hidden input ───────────────────────────────────

    function updateUI() {
        redraw();

        // Update visible list
        listEl.innerHTML = '';
        boxes.forEach(function (b, i) {
            const li = document.createElement('li');
            li.className = 'bbox-list-item';
            li.innerHTML =
                '<span>' + (i + 1) + '. <strong>' + b.label + '</strong>' +
                ' &nbsp;x=' + b.x + ' y=' + b.y +
                ' w=' + b.width + ' h=' + b.height + '</span>' +
                '<button type="button" class="bbox-delete" data-i="' + i + '">✕</button>';
            listEl.appendChild(li);
        });

        // Attach delete handlers
        listEl.querySelectorAll('.bbox-delete').forEach(function (btn) {
            btn.addEventListener('click', function () {
                boxes.splice(parseInt(btn.dataset.i), 1);
                updateUI();
            });
        });

        // Sync to hidden input
        inputEl.value = JSON.stringify(boxes);
    }

    // ── Clear all button ────────────────────────────────────────
    document.getElementById('bbox-clear').addEventListener('click', function () {
        boxes = [];
        updateUI();
    });

})();
