import os, collections
BASE = r"D:\VERICORE PROJECT"

for kind in ["fake", "real"]:
    root = os.path.join(BASE, "data", "data", kind)
    print("\n==", kind, "==")
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            files = os.listdir(p)
            exts = collections.Counter(os.path.splitext(f)[1].lower() for f in files)
            print(f"{d:>10}: {len(files)} files {dict(exts)}")

froot = os.path.join(BASE, "Features", "Features")
print("\n== Features ==")
for d in sorted(os.listdir(froot)):
    p = os.path.join(froot, d)
    if os.path.isdir(p):
        files = os.listdir(p)
        print(d, len(files), files[:5])
    else:
        print("FILE:", d)