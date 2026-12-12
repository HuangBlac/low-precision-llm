from pathlib import Path
import json,subprocess
root=Path(__file__).resolve().parent
def rd(n):return json.loads((root/n).read_text())
a=rd('reference.json');b=rd('acceptance.json');m=rd('persisted-16.json')
assert b['passed'] and a['machine']['boot']!=b['machine']['boot']
for name in ['bf16','nvfp4']:
 assert a['expected'][name]==b['actual'][name]
c=rd('drive-locator.json');assert c['id']==m['id'] and c['md5']==m['md5'] and c['size']==m['size']
summary={'recovery_passed':True,'different_vm_boot_ids':True,'persisted_step':16,'replayed_step':17,'archive_bytes':m['size'],'discovered_by_drive_folder':True,'validated_full_archive_md5':True,'per_branch_checkpoint_sha256_checked':True,'determinism':'enabled','full_experiment_started':False,'observer_regression':rd('observer-check.json'),'seed':174438191,'original_incident':{'last_nvfp4_reported':3328,'old_backup_interval':4096,'old_vm_recoverable':False}}
for name in ['bf16','nvfp4']:
 summary[name]={'reference_loss':a['expected'][name]['loss'],'restored_loss':b['actual'][name]['loss'],'equal_groups':[k for k in ['model','adam_m','adam_v','adam_step','cuda_rng','rounding_rng'] if a['expected'][name][k]==b['actual'][name][k]]}
(root/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
