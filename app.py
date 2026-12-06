"""
é·åè§åº¦ Web App â Gamma ç
è¼¸å¥ï¼STLï¼ä¸ä¸é¡éª¨ + æ¤é« + INDEXï¼
è¼¸åºï¼JSON + 3 ä»½ STLï¼é¡éª¨ / æ¤é« / æ¼ç®æ³æ¯å°é½ï¼
"""
import os, io, base64, traceback
import numpy as np, trimesh
from flask import Flask, request, jsonify, render_template
import gamma_algorithm as ga
from gamma_algorithm import (select_abutment_angles, pairwise_max_angle,
                              compute_abutment_axis)

# ââ Render åå¥½çéåº¦è¨­å®ï¼æ¯é è¨­å¿« ~4Ãï¼ç²¾åº¦ç¥éï¼ââ
ga.OPTIM_TRIALS_GREEDY = 15
ga.OPTIM_TRIALS_ENUM   =  5
ga.TOP_K_COMBOS        = 20

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 60 * 1024 * 1024   # 60 MB

# ââââââââââââââââââââââââââââââââââââââââââââââââ
# å¹¾ä½å·¥å·
# ââââââââââââââââââââââââââââââââââââââââââââââââ

def get_geom(comp):
    v = comp.vertices
    c = v.mean(0)
    ax = np.linalg.eigh(np.cov((v - c).T))[1][:, -1]
    proj = (v - c) @ ax
    h = proj.max() - proj.min()
    r = np.linalg.norm(v - c - np.outer(proj, ax), axis=1)
    return {
        'center': c, 'axis': ax,
        'h': float(h), 'd': float(2 * r.mean()),
        'cv': float(r.std() / (r.mean() + 1e-9)),
        'mesh': comp
    }


def simplify_mesh(mesh, target_faces=8000):
    """Decimate high-poly mesh for lightweight web transfer."""
    n = len(mesh.faces)
    if n <= target_faces:
        return mesh
    try:
        import fast_simplification
        reduction = max(0.1, min(0.99, 1.0 - target_faces / n))
        pts   = mesh.vertices.astype(np.float32)
        faces = mesh.faces.astype(np.int32)
        pts_out, faces_out = fast_simplification.simplify(pts, faces,
                                                          target_reduction=reduction)
        return trimesh.Trimesh(vertices=pts_out, faces=faces_out)
    except Exception:
        # fallback: uniform face subsampling
        step = max(1, n // target_faces)
        new_faces = mesh.faces[::step]
        unique = np.unique(new_faces)
        vm = {int(v): i for i, v in enumerate(unique)}
        new_verts = mesh.vertices[unique]
        new_faces_r = np.array([[vm[int(v)] for v in f] for f in new_faces])
        return trimesh.Trimesh(vertices=new_verts, faces=new_faces_r)


def meshes_to_b64(meshes, simplify_faces=None):
    if not meshes:
        return None
    processed = [simplify_mesh(m, simplify_faces) if simplify_faces else m
                 for m in meshes]
    combined = trimesh.util.concatenate(processed)
    buf = io.BytesIO()
    combined.export(buf, file_type='stl')
    return base64.b64encode(buf.getvalue()).decode()


def create_abutment(impl_center, impl_ax, impl_h, abut_ax, is_upper,
                    radius=1.5, length=50):
    """
    æ¯å°é½åæ±é«ï¼å¾æ¤é«å¹³å°ç«¯å»¶ä¼¸ï¼æ¹å = abut_axï¼ä¸é¡ååï¼ã
    """
    impl_n = impl_ax / np.linalg.norm(impl_ax)
    abut_n = abut_ax / np.linalg.norm(abut_ax)

    # æ¤é«å¹³å°ï¼å æ¹ç«¯ï¼ä½ç½®ï¼ç¢ºä¿æ¹åæåå£è
    if is_upper:
        platform = impl_center - (impl_h / 2) * impl_n   # ä¸é¡ï¼å æ¹å¨ä¸
        direction = -abut_n if abut_n[2] >= 0 else abut_n # ç¢ºä¿ z < 0ï¼åä¸ï¼
    else:
        platform = impl_center + (impl_h / 2) * impl_n   # ä¸é¡ï¼å æ¹å¨ä¸
        direction = abut_n if abut_n[2] >= 0 else -abut_n # ç¢ºä¿ z > 0ï¼åä¸ï¼

    cyl_center = platform + (length / 2) * direction
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=36)

    # æè½ Z è»¸å°é½ direction
    z = np.array([0., 0., 1.])
    d = direction / np.linalg.norm(direction)
    if np.allclose(d, z):
        rot = np.eye(4)
    elif np.allclose(d, -z):
        rot = trimesh.transformations.rotation_matrix(np.pi, [1., 0., 0.])
    else:
        ax2 = np.cross(z, d); ax2 /= np.linalg.norm(ax2)
        ang = np.arccos(np.clip(np.dot(z, d), -1., 1.))
        rot = trimesh.transformations.rotation_matrix(ang, ax2)

    T = trimesh.transformations.translation_matrix(cyl_center)
    cyl.apply_transform(T @ rot)
    return cyl


# ââââââââââââââââââââââââââââââââââââââââââââââââ
# è·¯ç±
# ââââââââââââââââââââââââââââââââââââââââââââââââ

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        if 'stl' not in request.files:
            return jsonify({'error': 'è«ä¸å³ STL æªæ¡'}), 400

        raw_bytes = request.files['stl'].read()
        jaw_type = request.form.get('jaw_type', 'auto')  # 'upper' / 'lower' / 'auto'
        mesh = trimesh.load(io.BytesIO(raw_bytes), force='mesh', file_type='stl')

        # ââ å¤§æªæ¡é éæ¡æ¨£ï¼è¶é 15 è¬é¢åæ´é«å£ç¸®ï¼é¿å OOM ââ
        PRE_DECIMATE_LIMIT = 150_000
        if len(mesh.faces) > PRE_DECIMATE_LIMIT:
            try:
                import fast_simplification as _fs
                _r = max(0.1, min(0.98, 1.0 - PRE_DECIMATE_LIMIT / len(mesh.faces)))
                _pts, _fcs = _fs.simplify(
                    mesh.vertices.astype(np.float32),
                    mesh.faces.astype(np.int32),
                    target_reduction=float(_r)
                )
                mesh = trimesh.Trimesh(vertices=_pts, faces=_fcs)
            except Exception:
                pass   # å£ç¸®å¤±æå°±ç¹¼çºç¨åå§ mesh

        comps = mesh.split(only_watertight=False)

        idx_ref = None
        implants = []
        jaw_comps = []

        for c in comps:
            if len(c.vertices) < 4:   # åªè·³éå®å¨éåçï¼< 1 åä¸è§å½¢ï¼
                continue
            g = get_geom(c)
            h, d, cv = g['h'], g['d'], g['cv']
            if cv > 0.15:
                jaw_comps.append(g)
            elif 32 < h < 42 and 4 < d < 7:
                idx_ref = g
            elif 15 < h < 32 and 3 < d < 5.5:
                implants.append(g)
            else:
                jaw_comps.append(g)   # ä¸ç¬¦åæ¤é«/INDEX â æ­¸å¥é¡éª¨

        if not idx_ref:
            return jsonify({'error': 'æ¾ä¸å° INDEX åæ±é«ï¼h=32â42 mm, d=4â7 mmï¼'}), 400
        if not implants:
            return jsonify({'error': 'æ¾ä¸å°æ¤é«ï¼h=15â32 mm, d=3â5.5 mmï¼'}), 400

        # ä¾çå¼æ¹åï¼XY æè¿é°ï¼æåº
        cs = [g['center'] for g in implants]
        start = min(range(len(cs)), key=lambda i: cs[i][0])
        order = [start]
        rem = set(range(len(implants))) - {start}
        while rem:
            last = order[-1]
            nxt = min(rem, key=lambda i: np.linalg.norm(cs[i][:2] - cs[last][:2]))
            order.append(nxt)
            rem.remove(nxt)
        ordered = [implants[i] for i in order]

        # INDEX è»¸ï¼normalized æä¸ï¼
        ix = idx_ref['axis'].copy()
        ix = ix if ix[2] > 0 else -ix

        impl_axes   = []
        raw_angles  = []
        is_upper_list = []

        # å¤æ·ä¸ä¸é¡
        if jaw_type == 'upper':
            jaw_type_resolved = {i: True for i in range(len(ordered))}
        elif jaw_type == 'lower':
            jaw_type_resolved = {i: False for i in range(len(ordered))}
        else:
            # èªååµæ¸¬ï¼ä»¥æææ¤é«ä¸­å¿ Z å¼ä¸­ä½æ¸çºåç
            all_z = [g['center'][2] for g in ordered]
            z_mid = float(np.median(all_z))
            jaw_type_resolved = {i: bool(ordered[i]['center'][2] > z_mid)
                                  for i in range(len(ordered))}
            # è¥å¨é¨å¨ä¸­ä½æ¸åå´ï¼å®é¡ï¼ï¼åç¨é¡éª¨è·é¢è¼å©
            if len(set(jaw_type_resolved.values())) == 1 and jaw_comps:
                for i, ig in enumerate(ordered):
                    dists = [np.linalg.norm(j['center'] - ig['center']) for j in jaw_comps]
                    nj = jaw_comps[np.argmin(dists)]
                    jaw_type_resolved[i] = bool(nj['center'][2] > ig['center'][2])

        for i, ig in enumerate(ordered):
            ax = ig['axis'].copy()
            ax = ax if ax[2] > 0 else -ax
            raw = float(np.degrees(np.arccos(np.clip(abs(np.dot(ax, ix)), 0., 1.))))
            is_upper = jaw_type_resolved[i]

            impl_axes.append(ax)
            raw_angles.append(raw)
            is_upper_list.append(is_upper)

        # ââ ä¿é¶çª®èæ³ ââ
        result = select_abutment_angles(impl_axes, ix, raw_angles)
        angles      = result['angles']
        max_pw      = float(result['max_pairwise'])
        method      = result['method']
        abut_axes   = result['abut_axes']

        # ââ çææ¯å°é½ STL ââ
        abut_meshes = []
        for i, ig in enumerate(ordered):
            m = create_abutment(
                ig['center'], impl_axes[i], ig['h'],
                abut_axes[i], is_upper_list[i]
            )
            abut_meshes.append(m)

        # ââ çµåè¼¸åº STLï¼é¡éª¨+æ¤é«+æ¯å°é½ï¼ââ
        jaw_meshes  = [g['mesh'] for g in jaw_comps]
        impl_meshes = [g['mesh'] for g in ordered]

        # çµåä¸¦ç²¾ç°¡é¡éª¨ STLï¼ä¸å« INDEXï¼åç«¯ç¨ä¾æ¿æåå§ inputMeshï¼
        jaw_b64 = None
        if jaw_meshes:
            try:
                combined_jaw = trimesh.util.concatenate(jaw_meshes)
                final_jaw = simplify_mesh(combined_jaw, target_faces=15000)
                buf_j = io.BytesIO()
                final_jaw.export(buf_j, file_type='stl')
                jaw_b64 = base64.b64encode(buf_j.getvalue()).decode()
            except Exception:
                pass   # é¡éª¨ STL çæå¤±æå°±ç¥éï¼åç«¯æé±è inputMesh

        details = [
            {
                'implant_no': i + 1,
                'raw': round(raw_angles[i], 1),
                'angle': angles[i],
                'is_upper': is_upper_list[i],
            }
            for i in range(len(ordered))
        ]

        return jsonify({
            'success':     True,
            'n_implants':  len(ordered),
            'max_pairwise': round(max_pw, 2),
            'triggered':   method == 'enumeration',
            'details':     details,
            'jaw_stl':     jaw_b64,          # é¡éª¨ï¼å·²æé¤ INDEXï¼
            'implant_stl': meshes_to_b64(impl_meshes),
            'abutment_stl':meshes_to_b64(abut_meshes),
        })

    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
