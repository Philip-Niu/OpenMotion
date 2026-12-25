"""Offline real Git object/tree/blob proofs; no optional training dependencies."""
import json
import shutil
import subprocess
import zlib
from pathlib import Path
import pytest
from openmotion.integrations import supermimic as sm


@pytest.fixture
def snapshot(tmp_path):
    repo=tmp_path/'repo';repo.mkdir()
    def git(*args):
        return subprocess.check_output(['git','-c','core.autocrlf=false','-c','commit.gpgsign=false',
            '-c','user.name=Fixture','-c','user.email=fixture@example.invalid','-C',str(repo),*args])
    git('init','-q')
    (repo/'src/pkg').mkdir(parents=True)
    (repo/'src/pkg/__init__.py').write_bytes(b'value=1\n')
    (repo/'src/pkg/model.xml').write_bytes(b'<mujoco/>\n')
    (repo/'pyproject.toml').write_bytes(b'[project]\ndependencies=[]\n')
    (repo/'LICENSE').write_bytes(b'Fixture license\n')
    (repo/'README.md').write_bytes(b'Outside runtime subset\n')
    git('add','.');git('commit','-qm','Known fixture commit')
    commit=git('rev-parse','HEAD').decode().strip()
    entries=[]
    for line in git('ls-tree','-rt','HEAD').decode().splitlines():
        info,path=line.split('\t');mode,kind,sha=info.split()
        entries.append(dict(path=path,mode=mode,type=kind,sha=sha))
    tree=tmp_path/'tree.json'
    tree.write_text(json.dumps(dict(sha='untrusted metadata is intentionally wrong',tree=entries,truncated=False)))
    root=tmp_path/'snapshot';root.mkdir();shutil.copytree(repo/'src',root/'src')
    for name in ['pyproject.toml','LICENSE']:shutil.copyfile(repo/name,root/name)
    return root,commit,dict(git_repository=str(repo),tree_manifest=str(tree)),repo


def test_real_snapshot_proof_binds_actual_commit_tree_and_full_runtime_subset(snapshot):
    root,commit,proof,repo=snapshot
    report=sm.verify_runtime_snapshot(root,commit,proof)
    assert report['passed'] and report['commit_sha1']==commit
    assert report['root_tree_sha1']==subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD^{tree}']).decode().strip()
    assert report['runtime_files_verified']==4
    assert report['whole_checkout_verified'] is False
    assert not (root/'README.md').exists() # explicitly not a full-checkout claim


@pytest.mark.parametrize('bad',['blob','tree','truncated','unsafe_path','missing_file','extra_source','wrong_root','missing_manifest','missing_repository','missing_commit'])
def test_snapshot_tampering_and_missing_proofs_fail_closed(snapshot,bad):
    root,commit,proof,repo=snapshot
    if bad=='blob':(root/'src/pkg/model.xml').write_bytes(b'<tampered/>')
    if bad=='tree':
        p=Path(proof['tree_manifest']);j=json.loads(p.read_text());j['tree'][-1]['sha']='a'*40;p.write_text(json.dumps(j))
    if bad=='truncated':
        p=Path(proof['tree_manifest']);j=json.loads(p.read_text());j['truncated']=True;p.write_text(json.dumps(j))
    if bad=='unsafe_path':
        p=Path(proof['tree_manifest']);j=json.loads(p.read_text());j['tree'][0]['path']='../escape';p.write_text(json.dumps(j))
    if bad=='missing_file':(root/'LICENSE').rename(root/'LICENSE.unavailable')
    if bad=='extra_source':(root/'src/pkg/injected.py').write_text('injected=True')
    if bad=='wrong_root':root=root/'absent'
    if bad=='missing_manifest':proof['tree_manifest']+='absent'
    if bad=='missing_repository':proof['git_repository']+='absent'
    if bad=='missing_commit':commit='a'*40
    with pytest.raises(ValueError):sm.verify_runtime_snapshot(root,commit,proof)


def test_actual_corrupted_commit_object_is_rehashed_not_accepted_by_filename(snapshot):
    root,commit,proof,repo=snapshot
    p=repo/'.git/objects'/commit[:2]/commit[2:]
    original=p.read_bytes();_,body=zlib.decompress(original).split(b'\0',1)
    body+=b'tampered message\n'
    p.chmod(0o644)
    p.write_bytes(zlib.compress(b'commit '+str(len(body)).encode()+b'\0'+body))
    with pytest.raises(ValueError,match='commit object SHA1 differs'):
        sm.verify_runtime_snapshot(root,commit,proof)


def test_declared_commit_cannot_hide_source_blob_tampering(snapshot):
    root,commit,proof,repo=snapshot
    tree=Path(proof['tree_manifest']);j=json.loads(tree.read_text());j['sha']=commit;tree.write_text(json.dumps(j))
    (root/'src/pkg/__init__.py').write_text('value=999')
    with pytest.raises(ValueError,match='blob mismatch'):sm.verify_runtime_snapshot(root,commit,proof)


def test_unverified_identity_never_imports_source_configuration(monkeypatch):
    monkeypatch.setattr(sm,'git',lambda *a:None)
    def probe(argv,**kw):
        assert 'load_env_cfg' not in str(argv)
        return subprocess.CompletedProcess(argv,1,'','missing runtime')
    monkeypatch.setattr(sm,'_probe',probe)
    report=sm.doctor(dict(source='missing',mjlab_source='missing',python='missing'))
    assert report['official_config_probe']['skipped']
    assert report['status']=='external_runner_blocked'


def test_snapshot_object_reads_disable_replacement_lazy_fetch_and_all_transports(snapshot,monkeypatch):
    root,commit,proof,repo=snapshot
    original=sm.subprocess.run
    def checked(argv,**kw):
        if 'cat-file' in argv:
            assert kw['env']['GIT_NO_REPLACE_OBJECTS']=='1'
            assert kw['env']['GIT_NO_LAZY_FETCH']=='1'
            assert kw['env']['GIT_ALLOW_PROTOCOL']==''
        return original(argv,**kw)
    monkeypatch.setattr(sm.subprocess,'run',checked)
    assert sm.verify_runtime_snapshot(root,commit,proof)['passed']
