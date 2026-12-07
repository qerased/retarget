// Build against BoneViz's existing io/core targets and Qt6; no scene mutation.
#include "SkeletonImporter.h"
#include <QCoreApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QFile>
#include <iostream>
int main(int argc,char**argv){
 QCoreApplication app(argc,argv); if(argc!=3){std::cerr<<"input.fbx output.json\n";return 2;}
 SkeletonImporter importer;auto sk=importer.loadFromFile(QString::fromLocal8Bit(argv[1]));
 if(!sk){std::cerr<<importer.lastError().toStdString();return 1;}
 sk->resetPose();QJsonArray joints;
 for(const auto& j:sk->joints){auto p=j.globalPosition;auto q=j.globalRotation;
 joints.append(QJsonObject{{"id",j.id},{"name",QString::fromStdString(j.name)},{"parent",j.parentId},{"position",QJsonArray{p.x(),p.y(),p.z()}},{"global_rotation_wxyz",QJsonArray{q.scalar(),q.x(),q.y(),q.z()}}});}
 QFile out(QString::fromLocal8Bit(argv[2]));if(!out.open(QIODevice::WriteOnly))return 1;
 out.write(QJsonDocument(QJsonObject{{"source",QString::fromLocal8Bit(argv[1])},{"joints",joints},{"animation_count",int(sk->animations.size())},{"view","BoneViz resetPose; same importer and scale handling as viewer"}}).toJson());
}
