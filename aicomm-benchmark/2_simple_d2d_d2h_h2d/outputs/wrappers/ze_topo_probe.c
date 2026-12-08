/* Diagnostic-only Level Zero topology + fabric counter probe (not the benchmark). */
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void uuidstr(const uint8_t*u,char*o){for(int i=0;i<16;i++)sprintf(o+2*i,"%02x",u[i]);}
static void bdfstr(uint32_t d,uint32_t b,uint32_t dv,uint32_t f,char*o){sprintf(o,"%04x:%02x:%02x.%x",d,b,dv,f);}
int main(int argc,char**argv){
  int A=argc>1?atoi(argv[1]):0,B=argc>2?atoi(argv[2]):2;
  if(zeInit(0)){printf("{\"error\":\"zeInit\"}\n");return 2;}
  uint32_t nd=0; zeDriverGet(&nd,NULL); ze_driver_handle_t drv[8]; zeDriverGet(&nd,drv);
  uint32_t n=0; zeDeviceGet(drv[0],&n,NULL); ze_device_handle_t *d=calloc(n,sizeof(*d)); zeDeviceGet(drv[0],&n,d);
  char bdf[64][32]; char ruu[64][40];
  printf("{\"ZE_FLAT_DEVICE_HIERARCHY\":\"%s\",\"ZE_AFFINITY_MASK\":\"%s\",\"device_count\":%u,\"devices\":[",
    getenv("ZE_FLAT_DEVICE_HIERARCHY")?getenv("ZE_FLAT_DEVICE_HIERARCHY"):"(unset)",getenv("ZE_AFFINITY_MASK")?getenv("ZE_AFFINITY_MASK"):"(unset)",n);
  for(uint32_t i=0;i<n;i++){
    ze_device_properties_t p={.stype=ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES}; zeDeviceGetProperties(d[i],&p);
    ze_pci_ext_properties_t x={.stype=ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES}; ze_result_t xr=zeDevicePciGetPropertiesExt(d[i],&x);
    ze_device_handle_t r=NULL; ze_result_t rr=zeDeviceGetRootDevice(d[i],&r);
    char u[40],ru[40]="null"; uuidstr(p.uuid.id,u);
    if(rr==0&&r){ze_device_properties_t rp={.stype=ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES}; zeDeviceGetProperties(r,&rp); uuidstr(rp.uuid.id,ru);}
    bdfstr(x.address.domain,x.address.bus,x.address.device,x.address.function,bdf[i]); strcpy(ruu[i],ru);
    printf("%s{\"index\":%u,\"name\":\"%s\",\"uuid\":\"%s\",\"flags\":%u,\"is_subdevice\":%d,\"subdeviceId\":%u,\"pci_ext_rc\":%d,\"bdf\":\"%s\",\"root_rc\":%d,\"root_uuid\":\"%s\"}",
      i?",":"",i,p.name,u,p.flags,!!(p.flags&ZE_DEVICE_PROPERTY_FLAG_SUBDEVICE),p.subdeviceId,xr,bdf[i],rr,ru);
  }
  printf("],\"pair\":{\"a\":%d,\"b\":%d",A,B);
  if(A<(int)n&&B<(int)n){
    ze_bool_t ab=0,ba=0; zeDeviceCanAccessPeer(d[A],d[B],&ab); zeDeviceCanAccessPeer(d[B],d[A],&ba);
    ze_device_p2p_properties_t pp={.stype=ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES}; zeDeviceGetP2PProperties(d[A],d[B],&pp);
    printf(",\"can_access_a_to_b\":%d,\"can_access_b_to_a\":%d,\"p2p_flags\":%u,\"bdf_a\":\"%s\",\"bdf_b\":\"%s\",\"distinct_bdf\":%d,\"root_uuid_a\":\"%s\",\"root_uuid_b\":\"%s\",\"distinct_root\":%d",
      ab,ba,pp.flags,bdf[A],bdf[B],strcmp(bdf[A],bdf[B])!=0,ruu[A],ruu[B],strcmp(ruu[A],ruu[B])!=0);
  }
  printf("},\"sysman\":");
  if(zesInit(0)){printf("{\"error\":\"zesInit\"}}\n");return 0;}
  uint32_t sd=0; zesDriverGet(&sd,NULL); zes_driver_handle_t sdr[8]; zesDriverGet(&sd,sdr);
  uint32_t sn=0; zesDeviceGet(sdr[0],&sn,NULL); zes_device_handle_t *s=calloc(sn,sizeof(*s)); zesDeviceGet(sdr[0],&sn,s);
  printf("{\"device_count\":%u,\"devices\":[",sn);
  for(uint32_t i=0;i<sn;i++){
    zes_pci_properties_t pp={.stype=ZES_STRUCTURE_TYPE_PCI_PROPERTIES}; zesDevicePciGetProperties(s[i],&pp);
    char b[32]; bdfstr(pp.address.domain,pp.address.bus,pp.address.device,pp.address.function,b);
    uint32_t np=0; ze_result_t er=zesDeviceEnumFabricPorts(s[i],&np,NULL); zes_fabric_port_handle_t *fp=calloc(np?np:1,sizeof(*fp)); if(np) zesDeviceEnumFabricPorts(s[i],&np,fp);
    printf("%s{\"index\":%u,\"bdf\":\"%s\",\"enum_ports_rc\":%d,\"ports\":[",i?",":"",i,b,er,np);
    for(uint32_t k=0;k<np;k++){
      zes_fabric_port_properties_t fpp={.stype=ZES_STRUCTURE_TYPE_FABRIC_PORT_PROPERTIES}; ze_result_t a=zesFabricPortGetProperties(fp[k],&fpp);
      zes_fabric_port_state_t st={.stype=ZES_STRUCTURE_TYPE_FABRIC_PORT_STATE}; ze_result_t c=zesFabricPortGetState(fp[k],&st);
      zes_fabric_port_throughput_t th; memset(&th,0,sizeof th); ze_result_t t=zesFabricPortGetThroughput(fp[k],&th);
      printf("%s{\"props_rc\":%d,\"model\":\"%s\",\"onSubdevice\":%d,\"subdeviceId\":%u,\"fabricId\":%u,\"attachId\":%u,\"port\":%u,\"state_rc\":%d,\"status\":%d,\"remote_fabricId\":%u,\"remote_attachId\":%u,\"remote_port\":%u,\"thr_rc\":%d,\"timestamp\":%llu,\"rx\":%llu,\"tx\":%llu}",
        k?",":"",a,fpp.model,fpp.onSubdevice,fpp.subdeviceId,fpp.portId.fabricId,fpp.portId.attachId,fpp.portId.portNumber,c,st.status,st.remotePortId.fabricId,st.remotePortId.attachId,st.remotePortId.portNumber,
        t,(unsigned long long)th.timestamp,(unsigned long long)th.rxCounter,(unsigned long long)th.txCounter);
    }
    printf("]}");
  }
  printf("]}}\n"); return 0;
}
