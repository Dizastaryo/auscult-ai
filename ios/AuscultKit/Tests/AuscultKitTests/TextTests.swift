import Foundation
import XCTest
@testable import AuscultKit

final class AudioInfoTests: XCTestCase {
    func testWAVHeader() {
        let info = AudioInfo.read(WAV.make(seconds: 20, rate: 4000))
        XCTAssertEqual(info?.format, .wav)
        XCTAssertEqual(info?.sampleRate, 4000)
        XCTAssertEqual(info?.channels, 1)
        XCTAssertEqual(info?.seconds ?? 0, 20, accuracy: 0.001)
        XCTAssertNil(AudioInfo.check(WAV.make(seconds: 20)).1)
    }

    func testPhoneFormatsAreLeftToTheServer() {
        // the first bytes of what phones and stethoscope apps save; the length is measured by the server
        let m4a = Data([0, 0, 0, 0x20] + Array("ftypM4A ".utf8) + [UInt8](repeating: 0, count: 8))
        let mp3 = Data(Array("ID3".utf8) + [4, 0, 0, 0, 0, 0, 0])
        let frame = Data([0xFF, 0xFB, 0x90, 0x64] + [UInt8](repeating: 0, count: 8))
        let adts = Data([0xFF, 0xF1, 0x50, 0x80] + [UInt8](repeating: 0, count: 8))
        let ogg = Data(Array("OggS".utf8) + [UInt8](repeating: 0, count: 8))
        let caf = Data(Array("caff".utf8) + [UInt8](repeating: 0, count: 8))
        let amr = Data(Array("#!AMR\n".utf8) + [UInt8](repeating: 0, count: 8))
        for (data, format) in [(m4a, AudioInfo.Format.m4a), (mp3, .mp3), (frame, .mp3), (adts, .aac), (ogg, .ogg), (caf, .caf), (amr, .amr)] {
            let (info, problem) = AudioInfo.check(data)
            XCTAssertEqual(info?.format, format)
            XCTAssertNil(problem)                                        // not refused here: the server judges it
            XCTAssertNil(info?.seconds)
        }
        XCTAssertTrue(AudioInfo.Format.m4a.lossy && AudioInfo.Format.mp3.lossy && !AudioInfo.Format.wav.lossy && !AudioInfo.Format.flac.lossy)
        XCTAssertEqual(Texts.fileInfo(AudioInfo.read(m4a)), "M4A")
        XCTAssertEqual(Texts.fileInfo(AudioInfo.read(WAV.make(seconds: 20))), Texts.seconds(20))
        XCTAssertEqual(Multipart.audioType("Запись.M4A"), "audio/mp4")
        XCTAssertEqual(AudioInfo.check(Data("%PDF-1.7".utf8)).1, .notAudio)
    }

    func testLimitsMatchTheServer() {
        XCTAssertEqual(AudioInfo.check(WAV.make(seconds: 4)).1, .tooShort)
        XCTAssertEqual(AudioInfo.check(WAV.make(seconds: 121, rate: 2000)).1, .tooLong)
        XCTAssertEqual(AudioInfo.check(WAV.make(seconds: 10, rate: 1000)).1, .lowRate)
        XCTAssertEqual(AudioInfo.check(Data("hello".utf8)).1, .notAudio)
        XCTAssertEqual(AudioInfo.check(Data()).1, .notAudio)
    }

    func testFLACStreamInfo() {
        // fLaC + STREAMINFO header (last block, length 34): 44100 Hz, 2 channels, 16 bits, 441000 samples = 10 s
        var b: [UInt8] = Array("fLaC".utf8) + [0x80, 0x00, 0x00, 0x22]
        b += [0x10, 0x00, 0x10, 0x00, 0, 0, 0, 0, 0, 0]
        let rate: Int = 44100, channels: Int = 2, bits: Int = 16, total: Int = 441_000
        // one byte at a time, each part typed: long literal expressions are too slow for the type checker
        let rateLow: Int = (rate & 0xF) << 4
        let chans: Int = (channels - 1) << 1
        let bitsHigh: Int = (bits - 1) >> 4
        let bitsLow: Int = ((bits - 1) & 0xF) << 4
        let totalHigh: Int = (total >> 32) & 0xF
        let b10 = UInt8(rate >> 12)
        let b11 = UInt8((rate >> 4) & 0xFF)
        let b12 = UInt8(rateLow | chans | bitsHigh)
        let b13 = UInt8(bitsLow | totalHigh)
        let b14 = UInt8((total >> 24) & 0xFF)
        let b15 = UInt8((total >> 16) & 0xFF)
        let b16 = UInt8((total >> 8) & 0xFF)
        let b17 = UInt8(total & 0xFF)
        b += [b10, b11, b12, b13, b14, b15, b16, b17]
        b += [UInt8](repeating: 0, count: 16)
        let info = AudioInfo.read(Data(b))
        XCTAssertEqual(info?.format, .flac)
        XCTAssertEqual(info?.sampleRate, 44100)
        XCTAssertEqual(info?.channels, 2)
        XCTAssertEqual(info?.seconds ?? 0, 10, accuracy: 0.001)
    }

    func testMultipartCarriesSitesAndFiles() {
        var m = Multipart()
        m.field("sites", "PV,MV")
        m.file("files", name: "a\"b.wav", type: "audio/wav", data: Data([1, 2, 3]))
        let body = String(decoding: m.finish(), as: UTF8.self)
        XCTAssertTrue(body.contains("name=\"sites\"\r\n\r\nPV,MV\r\n"))
        XCTAssertTrue(body.contains("filename=\"ab.wav\""))
        XCTAssertTrue(body.hasSuffix("--\(m.boundary)--\r\n"))
    }
}

final class TextTests: XCTestCase {
    func testRussianNumbers() {
        XCTAssertEqual([1, 2, 5, 11, 21, 22, 25, 111].map { Texts.plural($0, "год", "года", "лет") },
                       ["год", "года", "лет", "лет", "год", "года", "лет", "лет"])
    }

    func testPhoneIsMasked() {
        XCTAssertEqual(Texts.maskedPhone("+77011232145"), "+7 701 ••• 21 45")
    }

    func testChildCardFromCodes() throws {
        let rec = try decode(NewMessages.self, "recordings").messages
        let card = Texts.card(try XCTUnwrap(rec.compactMap(\.card).first))
        XCTAssertTrue(card.kicker.hasPrefix("Детская модель · Алия, 6 лет"))
        XCTAssertEqual(card.threshold, 0.45)
        XCTAssertNotNil(card.scale)
        XCTAssertEqual(card.rows.last?.value, "2 из 2 подошли")
    }

    func testAdultCardSaysTheAgeLimit() throws {
        let card = Texts.card(try decode(ResultDetail.self, "result_adult").card)
        XCTAssertTrue(card.kicker.hasPrefix("Взрослая модель · Айгерим, 34"))
        XCTAssertEqual(card.rows.map(\.label), ["Ритм", "Пульс", "Насосная функция", "Записи"])
        XCTAssertEqual(card.rows[2].value, "до 40 лет не оцениваем")          // the server does not judge it at 34, and the card says why
        XCTAssertTrue(card.note?.contains("До 40 лет") ?? false)
    }

    func testTheHeartbeatPictureNeverArguesWithTheVerdict() {
        let now = Date(), alia = MockServer.person("p", "Алия", "child", age: 6, now: now)
        let person = MockServer.result(id: "r", person: alia, sites: [.AV], signs: true, at: now, chatId: nil).analysis
        let murmur = MockServer.heartCycle(murmur: true, child: true), quiet = MockServer.heartCycle(murmur: false, child: true)
        XCTAssertEqual(person.shownCycle, murmur)
        XCTAssertEqual(murmur.runs.map { $0.part }, [.tone, .murmur, .tone, .quiet])
        XCTAssertEqual(quiet.runs.map { $0.part }, [.tone, .quiet, .tone, .quiet])
        XCTAssertEqual(murmur.runs.first?.from, 0)
        XCTAssertEqual(murmur.runs.last?.to, 119)                                 // nothing of the beat is left out
        XCTAssertTrue(zip(murmur.runs, murmur.runs.dropFirst()).allSatisfy { $0.to == $1.from })
        XCTAssertEqual(murmur.part(5), .tone)                                     // inside the first tone, whatever the murmur curve says
        XCTAssertEqual(murmur.part(40), .murmur)
        XCTAssertTrue(murmur.hasMurmur && !quiet.hasMurmur)
        XCTAssertTrue(Texts.heartbeat(murmur, person).contains("слышит шум"))
        XCTAssertFalse(Texts.heartbeat(quiet, person).contains("тихо"))           // signs: the picture does not reassure
        var clean = person
        clean.child?.verdict = "no_signs"
        clean.child?.murmurProbability = 0.05
        XCTAssertTrue(Texts.heartbeat(quiet, clean).contains("тихо"))
        clean.child?.verdict = "unclear"
        XCTAssertFalse(Texts.heartbeat(quiet, clean).contains("тихо"))
        XCTAssertEqual(Texts.heartbeatFacts(quiet), "Усреднено ударов: 41. Длительность одного: 0,56 с")
    }

    func testSignsTitlesNeverSayDiagnosis() {
        for v in Verdict.allCases {
            let c = ResultCard(resultId: "r", person: "Алия", personId: nil, createdAt: Date(), verdict: v, model: "детская", reliability: "normal",
                               urgentSymptoms: [], symptoms: nil, recordings: [], child: .init(verdict: v.rawValue, murmurHeard: true, resembles: "VSD"),
                               adult: nil, branch: .child, ageYears: 6)
            let t = Texts.card(c)
            XCTAssertFalse(t.title.lowercased().contains("порок есть"))
            XCTAssertEqual(t.rows.contains { $0.label == "Похоже на" }, v == .signs)
        }
    }

    func testHistoryGroups() {
        var cal = Calendar.russian
        cal.timeZone = TimeZone(identifier: "UTC")!
        let now = ServerDate.parse("2026-12-05T12:00:00Z")!
        XCTAssertEqual(Texts.historyGroup(ServerDate.parse("2026-12-05T08:00:00Z")!, now: now, calendar: cal), "Сегодня")
        XCTAssertEqual(Texts.historyGroup(ServerDate.parse("2026-12-04T08:00:00Z")!, now: now, calendar: cal), "Вчера")
        XCTAssertEqual(Texts.historyGroup(ServerDate.parse("2026-11-18T08:00:00Z")!, now: now, calendar: cal), "Ноябрь")
        XCTAssertEqual(Texts.historyGroup(ServerDate.parse("2025-11-18T08:00:00Z")!, now: now, calendar: cal), "Ноябрь 2025")
    }
}

final class ReportTests: XCTestCase {
    func testChildReport() throws {
        let d = try decode(ResultDetail.self, "result_child")
        let alia = try decode(Me.self, "me").people[1]
        let r = Report.make(d, person: alia)
        XCTAssertEqual(r.patient.map(\.label), ["Имя", "Дата рождения", "Дата проверки", "Жалобы (со слов родителя)", "Факторы риска", "Со слов"])
        XCTAssertEqual(r.patient[3].value, "быстро устаёт")
        XCTAssertEqual(r.recordings.map(\.label), ["Лёгочная точка (2)", "Митральная точка (4)"])
        XCTAssertTrue(r.finding.contains("порог 0,45"))
        XCTAssertTrue(r.method.contains("340"))
        XCTAssertTrue(r.fileName.hasSuffix(".pdf"))
    }

    func testAdultReport() throws {
        let r = Report.make(try decode(ResultDetail.self, "result_adult"), person: nil)
        XCTAssertTrue(r.finding.hasPrefix("Ритм:"))
        XCTAssertTrue(r.limits.contains("40"))
        XCTAssertEqual(r.recordings.count, 4)
    }
}

final class ServerAndFilesTests: XCTestCase {
    func testServerAddressAsTyped() {
        XCTAssertEqual(ServerURL.normalize("192.168.1.5")?.absoluteString, "http://192.168.1.5:8000")
        XCTAssertEqual(ServerURL.normalize(" 192.168.1.5:9000/ ")?.absoluteString, "http://192.168.1.5:9000")
        XCTAssertEqual(ServerURL.normalize("http://10.0.0.2:8000/v1/chats")?.absoluteString, "http://10.0.0.2:8000")
        XCTAssertEqual(ServerURL.normalize("Mac.local")?.absoluteString, "http://mac.local:8000")
        XCTAssertEqual(ServerURL.normalize("api.example.ru")?.absoluteString, "https://api.example.ru")
        XCTAssertEqual(ServerURL.normalize("https://api.example.ru/")?.absoluteString, "https://api.example.ru")
        for bad in ["", "ftp://x.ru", "http://", "a b", "1.2.3.4:99999", "host:abc"] { XCTAssertNil(ServerURL.normalize(bad), bad) }
        XCTAssertEqual(ServerURL.label(URL(string: "http://192.168.1.5:8000")!), "192.168.1.5:8000")
    }

    func testPointFromFileName() {
        XCTAssertEqual(Texts.site(fromFileName: "50001_AV.wav"), .AV)
        XCTAssertEqual(Texts.site(fromFileName: "child-murmur_MV.wav"), .MV)
        XCTAssertEqual(Texts.site(fromFileName: "1005263204_APEX_PCG.wav"), .MV)
        XCTAssertEqual(Texts.site(fromFileName: "adult-low-ef_TV.flac"), .TV)
        XCTAssertNil(Texts.site(fromFileName: "child-asd.wav"))
        XCTAssertNil(Texts.site(fromFileName: "Recording 12.wav"))
    }
}

final class LegalTests: XCTestCase {
    func testDocumentsAreComplete() {
        XCTAssertEqual(Legal.all.map(\.id), ["terms", "privacy"])
        for d in Legal.all { XCTAssertGreaterThanOrEqual(d.sections.count, 5, d.id) }
        XCTAssertTrue(Legal.privacy.sections.contains { $0.text.contains("Claude") }, "the transfer to the AI provider is disclosed")
        XCTAssertTrue(Legal.consentLine.contains("данных о здоровье"))
    }
}


final class PlanActionsTests: XCTestCase {
    func plan(_ urgency: String, _ specialist: String) -> Plan {
        Plan(person: "Алия", personId: "p1", resultId: "r1", urgency: urgency, specialist: specialist,
             tests: [.init(code: "echo", why: "x"), .init(code: "ecg", why: "y"), .init(code: "holter", why: "z")], summary: "")
    }

    func testReminderFollowsTheUrgency() {
        XCTAssertNil(Texts.reminder(plan("now", "emergency")))
        XCTAssertEqual(Texts.reminder(plan("days", "cardiologist"))?.afterDays, 1)
        XCTAssertEqual(Texts.reminder(plan("weeks", "pediatric_cardiologist"))?.afterDays, 3)
        XCTAssertEqual(Texts.reminder(plan("routine", "pediatrician"))?.afterDays, 14)
        let r = Texts.reminder(plan("weeks", "pediatric_cardiologist"))!
        XCTAssertEqual(r.title, "Запись к врачу: Алия")
        XCTAssertTrue(r.body.contains("детский кардиолог") && r.body.contains("УЗИ сердца") && !r.body.contains("Холтер"))
    }

    func testMapsLookForTheRightDoctor() {
        XCTAssertEqual(Texts.mapsQuery(plan("weeks", "pediatric_cardiologist")), "детский кардиолог")
        XCTAssertNil(Texts.mapsQuery(plan("now", "emergency")))
    }
}

final class KazakhTests: XCTestCase {
    override func tearDown() { Lang.current = .ru }

    func testTheInterfaceSpeaksKazakh() throws {
        Lang.current = .kk
        let card = try decode(ResultDetail.self, "result_child").card
        let t = Texts.card(card)
        XCTAssertFalse(t.rows.isEmpty)
        XCTAssertTrue(t.rows.contains { $0.label == "Шу жазбалардағы" || $0.label == "Жазбалардағы шу" }, "\(t.rows.map(\.label))")
        XCTAssertEqual(Texts.specialist("pediatric_cardiologist"), "Балалар кардиологы")
        XCTAssertEqual(Texts.urgency("weeks").title, "2–4 апта ішінде")
        XCTAssertEqual(Texts.plural(5, "запись", "записи", "записей"), "жазба")      // Kazakh keeps the noun after a number
        XCTAssertEqual(L("Прикреплено {0} из {1}", 2, 4), "Тіркелді: 2 / 4")
        XCTAssertTrue(Legal.consentLine.contains("келісім"))
        Lang.current = .ru
        XCTAssertEqual(Texts.specialist("pediatric_cardiologist"), "Детский кардиолог")       // and back at once
    }

    func testEverySentenceHasItsKazakh() {
        // a sentence with no Kazakh falls back to Russian; the table must cover what the code shows (ios/l10n/build.py checks it)
        Lang.current = .kk
        for key in ["Новая проверка", "Записать ещё раз", "Что делать дальше?", "Найти рядом"] {
            XCTAssertNotEqual(L(key), key, key)
        }
    }
}
